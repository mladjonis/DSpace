from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from config.search_modes import SEARCH_MODE_TITLE_LOOKUP


_VALID_ARM_STATES = {"ok", "zero_hits", "error", "not_run"}
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class GateThresholds:

    #just as a fallback since values are overridden from the config below..
    dense_min_score: float = 0.55
    dense_min_margin: float = 0.0
    lexical_min_score: float = 7.5
    lexical_min_query_coverage: float = 0.50
    lexical_min_margin_ratio: float = 0.0
    dual_arm_dense_floor: float = 0.40
    dual_arm_lexical_floor: float = 2.0
    dual_arm_min_query_coverage: float = 0.40
    filtered_dense_min_score: float = 0.30
    filtered_dense_min_query_coverage: float = 0.25
    min_credible_hits: int = 1

    @classmethod
    def from_config(cls, retrieval_config: Any) -> "GateThresholds":
        dense_min_score = retrieval_config.no_answer_dense_min_score
        if dense_min_score is None:
            dense_min_score = (
                cls.dense_min_score
                if retrieval_config.enable_hybrid_search
                else retrieval_config.no_answer_threshold
            )
        return cls(
            dense_min_score=float(dense_min_score),
            dense_min_margin=float(retrieval_config.no_answer_dense_min_margin),
            lexical_min_score=float(retrieval_config.no_answer_lexical_min_score),
            lexical_min_query_coverage=float(
                retrieval_config.no_answer_lexical_min_query_coverage
            ),
            lexical_min_margin_ratio=float(
                retrieval_config.no_answer_lexical_min_margin_ratio
            ),
            dual_arm_dense_floor=float(
                retrieval_config.no_answer_dual_arm_dense_floor
            ),
            dual_arm_lexical_floor=float(
                retrieval_config.no_answer_dual_arm_lexical_floor
            ),
            dual_arm_min_query_coverage=float(
                retrieval_config.no_answer_dual_arm_min_query_coverage
            ),
            filtered_dense_min_score=float(
                retrieval_config.no_answer_filtered_dense_min_score
            ),
            filtered_dense_min_query_coverage=float(
                retrieval_config.no_answer_filtered_dense_min_query_coverage
            ),
            min_credible_hits=max(
                1, int(retrieval_config.no_answer_min_credible_hits)
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _finite_float(value: Any) -> Optional[float]:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _serializable_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _serializable_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serializable_value(item) for item in value]
    return str(value)


def arm_status_from_result(
    result: Mapping[str, Any], result_key: str
) -> Dict[str, Any]:

    raw_status = str(result.get("status") or result.get("arm_status") or "").lower()
    error = result.get("error")
    if error or raw_status == "error":
        status = "error"
    elif raw_status in _VALID_ARM_STATES:
        status = raw_status
    else:
        status = "ok" if result.get(result_key) else "zero_hits"

    returned = len(result.get(result_key) or [])
    if status == "ok" and returned == 0:
        status = "zero_hits"
    elif status == "zero_hits" and returned:
        status = "ok"

    return {
        "status": status,
        "returned": returned,
        "error": _serializable_value(error) if error else None,
        "normalized_filters": dict(result.get("normalized_filters") or {}),
    }


def not_run_arm() -> Dict[str, Any]:
    return {
        "status": "not_run",
        "returned": 0,
        "error": None,
        "normalized_filters": {},
    }


def _tokens(text: str) -> List[str]:
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) > 1
    ]


def _flatten_text(value: Any) -> Iterable[str]:
    if value is None:
        return
    if isinstance(value, Mapping):
        for nested in value.values():
            yield from _flatten_text(nested)
        return
    if isinstance(value, (list, tuple, set)):
        for nested in value:
            yield from _flatten_text(nested)
        return
    yield str(value)


def _parent_id(metadata: Mapping[str, Any]) -> str:
    parent = metadata.get("parent_doc_id") or metadata.get("solr_id")
    if not parent:
        return ""
    parent = str(parent)
    if "-chunk" in parent:
        parent = parent.rsplit("-chunk", 1)[0]
    return parent


def _query_coverage(query_terms: Sequence[str], text: str) -> float:
    unique_terms = set(query_terms)
    if not unique_terms:
        return 0.0
    text_terms = set(_tokens(text))
    return len(unique_terms & text_terms) / len(unique_terms)


def _exact_fields(
    query_text: str,
    metadatas: Sequence[Mapping[str, Any]],
    exact_metadata_fields: Sequence[str],
) -> List[str]:
    query_tokens = _TOKEN_RE.findall(query_text.lower())
    if not query_tokens:
        return []

    matched: set[str] = set()
    for metadata in metadatas:
        for field in exact_metadata_fields:
            if field not in metadata:
                continue
            for raw_value in _flatten_text(metadata.get(field)):
                value_tokens = _TOKEN_RE.findall(str(raw_value).lower())
                if not value_tokens or len("".join(value_tokens)) < 3:
                    continue
                width = len(value_tokens)
                if any(
                    query_tokens[index : index + width] == value_tokens
                    for index in range(len(query_tokens) - width + 1)
                ):
                    matched.add(field)
    return sorted(matched)


def _documents_by_parent(
    search_results: Mapping[str, Any],
    context_docs: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, List[Any]]]:
    grouped: Dict[str, Dict[str, List[Any]]] = {}

    documents = search_results.get("documents") or []
    metadatas = search_results.get("metadatas") or []
    for document, metadata in zip(documents, metadatas):
        metadata = metadata or {}
        parent = _parent_id(metadata)
        if not parent:
            continue
        bucket = grouped.setdefault(parent, {"texts": [], "metadatas": []})
        bucket["texts"].append(str(document or ""))
        bucket["metadatas"].append(metadata)

    for document in context_docs:
        metadata = document.get("metadata") or {}
        parent = str(document.get("solr_id") or _parent_id(metadata))
        if not parent:
            continue
        bucket = grouped.setdefault(parent, {"texts": [], "metadatas": []})
        bucket["texts"].append(str(document.get("content") or ""))
        bucket["metadatas"].append(metadata)

    return grouped


def _normalise_arm(arm: Any) -> Dict[str, Any]:
    if not isinstance(arm, Mapping):
        return not_run_arm()
    status = str(arm.get("status") or "not_run").lower()
    if status not in _VALID_ARM_STATES:
        status = "error" if arm.get("error") else "not_run"
    return {
        "status": status,
        "returned": max(0, int(arm.get("returned") or 0)),
        "error": (
            _serializable_value(arm.get("error")) if arm.get("error") else None
        ),
        "normalized_filters": dict(arm.get("normalized_filters") or {}),
    }


def build_gate_evidence(
    *,
    search_results: Mapping[str, Any],
    context_docs: Sequence[Mapping[str, Any]],
    query_text: str,
    metadata_filters: Optional[Mapping[str, Any]] = None,
    exact_metadata_fields: Sequence[str] = (),
    filter_only: bool = False,
    hybrid_enabled: bool = True,
    require_materialized_context: bool = False,
) -> Dict[str, Any]:
    """Build a JSON-serializable gate input from a retrieval result."""

    retrieval = search_results.get("retrieval_evidence") or {}
    mode = str(
        retrieval.get("mode")
        or ("filter_only" if filter_only else "hybrid" if hybrid_enabled else "dense")
    )

    raw_arms = retrieval.get("arms") or {}
    if raw_arms:
        arms = {
            "dense": _normalise_arm(raw_arms.get("dense")),
            "lexical": _normalise_arm(raw_arms.get("lexical")),
            "filter": _normalise_arm(raw_arms.get("filter")),
        }
    elif mode == "filter_only":
        arms = {
            "dense": not_run_arm(),
            "lexical": not_run_arm(),
            "filter": arm_status_from_result(search_results, "documents"),
        }
    elif mode == "dense":
        arms = {
            "dense": arm_status_from_result(search_results, "documents"),
            "lexical": not_run_arm(),
            "filter": not_run_arm(),
        }
    else:
        arms = {
            "dense": arm_status_from_result(search_results, "documents"),
            "lexical": not_run_arm(),
            "filter": not_run_arm(),
        }

    raw_parents = retrieval.get("parents") or []
    if isinstance(raw_parents, Mapping):
        parent_rows = [dict(value, parent_id=key) for key, value in raw_parents.items()]
    else:
        parent_rows = [dict(row) for row in raw_parents if isinstance(row, Mapping)]

    if not parent_rows and mode in {"dense", "filter_only"}:
        best_by_parent: Dict[str, Dict[str, Any]] = {}
        for rank, (metadata, score) in enumerate(
            zip(
                search_results.get("metadatas") or [],
                search_results.get("similarity_scores") or [],
            ),
            start=1,
        ):
            parent = _parent_id(metadata or {})
            if not parent:
                continue
            numeric = _finite_float(score)
            row = best_by_parent.get(parent)
            if row is None or (numeric or 0.0) > (row.get("dense_score") or 0.0):
                best_by_parent[parent] = {
                    "parent_id": parent,
                    "dense_score": numeric if mode == "dense" else None,
                    "dense_rank": rank if mode == "dense" else None,
                    "lexical_score": None,
                    "lexical_rank": None,
                    "rrf_score": None,
                    "arms": ["dense"] if mode == "dense" else ["filter"],
                }
        parent_rows = list(best_by_parent.values())

    grouped = _documents_by_parent(search_results, context_docs)
    context_parent_ids = {
        str(document.get("solr_id") or _parent_id(document.get("metadata") or {}))
        for document in context_docs
        if document.get("solr_id") or _parent_id(document.get("metadata") or {})
    }
    query_terms = _tokens(query_text)
    enriched: List[Dict[str, Any]] = []
    for raw in parent_rows:
        parent = str(raw.get("parent_id") or "")
        if not parent:
            continue
        bucket = grouped.get(parent, {"texts": [], "metadatas": []})
        metadata_text = " ".join(
            part
            for metadata in bucket["metadatas"]
            for part in _flatten_text(metadata)
        )
        candidate_text = " ".join([*bucket["texts"], metadata_text])
        row = {
            "parent_id": parent,
            "dense_score": _finite_float(raw.get("dense_score")),
            "dense_ranking_score": _finite_float(
                raw.get("dense_ranking_score")
            ),
            "dense_rank": raw.get("dense_rank"),
            "lexical_score": _finite_float(raw.get("lexical_score")),
            "lexical_rank": raw.get("lexical_rank"),
            "rrf_score": _finite_float(raw.get("rrf_score")),
            "arms": sorted({str(arm) for arm in (raw.get("arms") or [])}),
            "query_term_coverage": round(
                _query_coverage(query_terms, candidate_text), 6
            ),
            "exact_match_fields": _exact_fields(
                query_text, bucket["metadatas"], exact_metadata_fields
            ),
        }
        enriched.append(row)

    if "served_parent_ids" in retrieval:
        served_ids = retrieval.get("served_parent_ids") or []
    else:
        served_ids = list(grouped)
    served_ids = [str(parent) for parent in served_ids]
    served = set(served_ids)
    if require_materialized_context:
        served &= context_parent_ids
    enriched = [row for row in enriched if row["parent_id"] in served]

    dense_scores = sorted(
        [
            score
            for row in parent_rows
            if (score := _finite_float(row.get("dense_score"))) is not None
        ],
        reverse=True,
    )
    lexical_scores = sorted(
        [
            score
            for row in parent_rows
            if (score := _finite_float(row.get("lexical_score"))) is not None
        ],
        reverse=True,
    )
    dense_margin = (
        dense_scores[0] - dense_scores[1]
        if len(dense_scores) > 1
        else 0.0
    )
    lexical_margin_ratio = 0.0
    if len(lexical_scores) > 1:
        second = lexical_scores[1]
        if lexical_scores[0] > 0:
            lexical_margin_ratio = (lexical_scores[0] - second) / lexical_scores[0]

    normalized_filters: Dict[str, Any] = {}
    for arm in (arms.get("filter"), arms.get("dense"), arms.get("lexical")):
        if isinstance(arm, Mapping) and arm.get("normalized_filters"):
            normalized_filters = dict(arm["normalized_filters"])
            break

    return {
        "mode": mode,
        "query": query_text,
        "metadata_filters": dict(metadata_filters or {}),
        "normalized_filters": normalized_filters,
        "filter_only": bool(filter_only),
        "require_materialized_context": bool(require_materialized_context),
        "arms": arms,
        "parents": enriched,
        "summary": {
            "returned_documents": len(search_results.get("documents") or []),
            "returned_parents": len(enriched),
            "candidate_parents": len(parent_rows),
            "materialized_context_parents": len(context_parent_ids),
            "context_materialization_failed": bool(
                require_materialized_context
                and search_results.get("documents")
                and not context_parent_ids
            ),
            "dense_top_score": dense_scores[0] if dense_scores else None,
            "dense_top_margin": round(dense_margin, 6),
            "lexical_top_score": lexical_scores[0] if lexical_scores else None,
            "lexical_top_margin_ratio": round(lexical_margin_ratio, 6),
        },
    }


def evaluate_gate_evidence(
    evidence: Mapping[str, Any],
    thresholds: GateThresholds,
    *,
    include_diagnostics: bool = True,
) -> Dict[str, Any]:
    """Return ``accept``, ``refuse`` or ``retrieval_error`` with a reason."""

    arms = evidence.get("arms") or {}
    parents = list(evidence.get("parents") or [])
    mode = str(evidence.get("mode") or "hybrid")
    error_arms = sorted(
        name
        for name, arm in arms.items()
        if isinstance(arm, Mapping) and arm.get("status") == "error"
    )

    def decision(value: str, reason: str, **details: Any) -> Dict[str, Any]:
        if not include_diagnostics:
            return {"decision": value, "reason": reason}
        return {
            "decision": value,
            "reason": reason,
            "degraded": bool(error_arms),
            "error_arms": error_arms,
            "thresholds": thresholds.to_dict(),
            "details": details,
            "evidence": dict(evidence),
        }

    summary = evidence.get("summary") or {}
    if summary.get("context_materialization_failed"):
        return decision("retrieval_error", "context_materialization_failed")

    if mode == "filter_only" or evidence.get("filter_only"):
        if (arms.get("filter") or {}).get("status") == "error":
            return decision("retrieval_error", "filter_arm_error")
        if parents:
            return decision(
                "accept",
                "filter_only_match",
                matched_parent_count=len(parents),
            )
        return decision("refuse", "filter_only_zero_hits")

    if mode == SEARCH_MODE_TITLE_LOOKUP:
        lexical_status = (arms.get("lexical") or {}).get("status")
        if lexical_status in {"error", "not_run"}:
            return decision(
                "retrieval_error",
                "title_lookup_lexical_arm_unavailable",
            )
        if parents:
            return decision(
                "accept",
                "title_lookup_match",
                matched_parent_count=len(parents),
            )
        return decision("refuse", "title_lookup_zero_hits")

    if not parents:
        if error_arms:
            return decision("retrieval_error", "retrieval_arm_error_no_evidence")
        return decision("refuse", "zero_hits")

    dense_margin = float(summary.get("dense_top_margin") or 0.0)
    lexical_margin = float(summary.get("lexical_top_margin_ratio") or 0.0)
    dense_healthy = (arms.get("dense") or {}).get("status") == "ok"
    lexical_healthy = (arms.get("lexical") or {}).get("status") == "ok"
    dense_credible = [
        row
        for row in parents
        if dense_healthy
        and row.get("dense_score") is not None
        and float(row["dense_score"]) >= thresholds.dense_min_score
    ]
    lexical_credible = [
        row
        for row in parents
        if lexical_healthy
        and row.get("lexical_score") is not None
        and float(row["lexical_score"]) >= thresholds.lexical_min_score
        and float(row.get("query_term_coverage") or 0.0)
        >= thresholds.lexical_min_query_coverage
    ]
    exact_matches = [
        row
        for row in parents
        if row.get("exact_match_fields")
        and float(row.get("query_term_coverage") or 0.0) >= 1.0
        and (
            (dense_healthy and row.get("dense_score") is not None)
            or (lexical_healthy and row.get("lexical_score") is not None)
        )
    ]
    dual_credible = [
        row
        for row in parents
        if dense_healthy
        and lexical_healthy
        and row.get("dense_score") is not None
        and row.get("lexical_score") is not None
        and float(row["dense_score"]) >= thresholds.dual_arm_dense_floor
        and float(row["lexical_score"]) >= thresholds.dual_arm_lexical_floor
        and float(row.get("query_term_coverage") or 0.0)
        >= thresholds.dual_arm_min_query_coverage
    ]
    filtered_dense_credible = [
        row
        for row in parents
        if evidence.get("metadata_filters")
        and dense_healthy
        and row.get("dense_score") is not None
        and float(row["dense_score"]) >= thresholds.filtered_dense_min_score
        and float(row.get("query_term_coverage") or 0.0)
        >= thresholds.filtered_dense_min_query_coverage
    ]

    if exact_matches:
        return decision(
            "accept",
            "exact_metadata_match",
            parent_id=exact_matches[0]["parent_id"],
            fields=exact_matches[0]["exact_match_fields"],
        )
    if (
        len(dual_credible) >= thresholds.min_credible_hits
        and dense_margin >= thresholds.dense_min_margin
        and lexical_margin >= thresholds.lexical_min_margin_ratio
    ):
        return decision(
            "accept",
            "dual_arm_evidence",
            credible_hit_count=len(dual_credible),
            parent_id=dual_credible[0]["parent_id"],
        )
    if len(filtered_dense_credible) >= thresholds.min_credible_hits:
        return decision(
            "accept",
            "filtered_dense_evidence",
            credible_hit_count=len(filtered_dense_credible),
            parent_id=filtered_dense_credible[0]["parent_id"],
        )
    if (
        len(dense_credible) >= thresholds.min_credible_hits
        and dense_margin >= thresholds.dense_min_margin
    ):
        return decision(
            "accept",
            "dense_evidence",
            credible_hit_count=len(dense_credible),
            top_score=dense_credible[0]["dense_score"],
        )
    if (
        len(lexical_credible) >= thresholds.min_credible_hits
        and lexical_margin >= thresholds.lexical_min_margin_ratio
    ):
        return decision(
            "accept",
            "lexical_evidence",
            credible_hit_count=len(lexical_credible),
            top_score=lexical_credible[0]["lexical_score"],
        )
    if error_arms:
        return decision("retrieval_error", "retrieval_arm_error_insufficient_evidence")
    return decision(
        "refuse",
        "insufficient_evidence",
        dense_credible_hits=len(dense_credible),
        lexical_credible_hits=len(lexical_credible),
        dual_credible_hits=len(dual_credible),
        filtered_dense_credible_hits=len(filtered_dense_credible),
    )


def evaluate_search_gate(
    *,
    search_results: Mapping[str, Any],
    context_docs: Sequence[Mapping[str, Any]],
    query_text: str,
    thresholds: GateThresholds,
    metadata_filters: Optional[Mapping[str, Any]] = None,
    exact_metadata_fields: Sequence[str] = (),
    filter_only: bool = False,
    hybrid_enabled: bool = True,
    require_materialized_context: bool = False,
) -> Dict[str, Any]:

    evidence = build_gate_evidence(
        search_results=search_results,
        context_docs=context_docs,
        query_text=query_text,
        metadata_filters=metadata_filters,
        exact_metadata_fields=exact_metadata_fields,
        filter_only=filter_only,
        hybrid_enabled=hybrid_enabled,
        require_materialized_context=require_materialized_context,
    )
    return evaluate_gate_evidence(evidence, thresholds)
