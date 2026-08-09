from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def hybrid_search_results(
    *,
    offset: int,
    limit: int,
    total_parents: int,
    bm25_num_found: int,
    documents: Optional[List[str]] = None,
    similarity_scores: Optional[List[float]] = None,
    metadatas: Optional[List[Dict[str, Any]]] = None,
    ids: Optional[List[str]] = None,
    retrieval_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    docs = documents or []
    return {
        "documents": docs,
        "similarity_scores": similarity_scores or [],
        "metadatas": metadatas or [],
        "ids": ids or [],
        "offset": offset,
        "limit": limit,
        "total_fetched": len(docs),
        "total_parents": total_parents,
        "bm25_num_found": bm25_num_found,
        "retrieval_evidence": retrieval_evidence or {},
    }


def aggregate_parent_score(
    chunk_scores: List[float], strategy: str, top_k: int
) -> float:
    if not chunk_scores:
        return 0.0
    sorted_scores = sorted(chunk_scores, reverse=True)
    if strategy == "max_score":
        return sorted_scores[0]
    top = sorted_scores[:top_k]
    if strategy == "sum_top_k":
        return sum(top)
    # mean_top_k (default)
    return sum(top) / len(top)


def parent_from_metadata(metadata: Dict[str, Any]) -> Optional[str]:
    pid = metadata.get("parent_doc_id")
    if pid:
        return str(pid)
    
    solr_id = metadata.get("solr_id")
    if solr_id and "-chunk" in str(solr_id):
        return str(solr_id).rsplit("-chunk", 1)[0]
    return str(solr_id) if solr_id else None


def extract_parent_id(metadata: Dict[str, Any], solr_id: str) -> str:
    if "parent_doc_id" in metadata:
        return metadata["parent_doc_id"]

    if "-chunk" in solr_id:
        return solr_id.rsplit("-chunk", 1)[0]

    return solr_id


def trim_parents_by_score_gap(
    sorted_parents: List[str],
    doc_scores: Dict[str, float],
    min_gap_ratio: float = 0.4,
) -> List[str]:
    if min_gap_ratio <= 0 or len(sorted_parents) <= 1:
        return sorted_parents

    scores = [float(doc_scores[p]) for p in sorted_parents]
    best_cut = len(sorted_parents)
    best_gap = 0.0
    for i in range(1, len(scores)):
        prev = scores[i - 1]
        if prev <= 0:
            continue
        gap = (prev - scores[i]) / prev
        if gap > best_gap:
            best_gap, best_cut = gap, i

    if best_gap >= min_gap_ratio:
        logger.info(
            "Parent gap cutoff kept %d/%d parents (gap=%.0f%% at rank %d)",
            best_cut,
            len(sorted_parents),
            best_gap * 100,
            best_cut,
        )
        return sorted_parents[:best_cut]
    return sorted_parents


def apply_gap_based_cutoff(
    search_results: Dict[str, Any], ratio: float = 0.75
) -> Dict[str, Any]:
    scores = search_results.get("similarity_scores") or []
    if not scores:
        return search_results
    top = max(scores)
    cutoff = top * ratio
    keep_indices = [i for i, s in enumerate(scores) if float(s) >= cutoff]
    if len(keep_indices) == len(scores):
        return search_results
    dropped = len(scores) - len(keep_indices)
    logger.info(
        "Gap-based cutoff dropped %d/%d results (top=%.4f cutoff=%.4f)",
        dropped,
        len(scores),
        top,
        cutoff,
    )
    filtered = dict(search_results)
    for key in ("documents", "similarity_scores", "metadatas", "ids"):
        if key in filtered:
            filtered[key] = [filtered[key][i] for i in keep_indices]
    filtered["total_fetched"] = len(keep_indices)
    return filtered
