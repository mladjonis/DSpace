from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from config.search_modes import SEARCH_MODE_TITLE_LOOKUP
from services.container import ServiceContainer
from services.rag.base import RagComponent
from services.rag.gating import arm_status_from_result, not_run_arm
from services.rag.scoring import (
    aggregate_parent_score,
    hybrid_search_results,
    parent_from_metadata,
)

logger = logging.getLogger(__name__)

_STABLE_PAGINATION_WINDOW_PAGES = 3
_TITLE_QUERY_FIELDS = "dc.title"


class Retriever(RagComponent):
    def __init__(self, container: ServiceContainer) -> None:
        super().__init__(container)

    def aggregate_chunks_by_parent(
        self, search_results: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        n_chunks = len(search_results.get("documents", []))
        if n_chunks == 0:
            return []

        parent_order: List[str] = []
        matched_by_parent: Dict[str, Dict[int, float]] = {}
        raw_chunks_by_parent: Dict[str, Dict[int, Dict[str, Any]]] = {}
        parent_best_similarity: Dict[str, float] = {}
        parent_first_metadata: Dict[str, Dict[str, Any]] = {}
        raw_ids = search_results.get("ids") or []

        for i in range(n_chunks):
            metadata = search_results["metadatas"][i]
            similarity_score = float(search_results["similarity_scores"][i])
            solr_id = metadata.get("solr_id", "")
            pid = parent_from_metadata(metadata) or solr_id
            if not pid:
                continue

            if pid not in matched_by_parent:
                parent_order.append(pid)
                matched_by_parent[pid] = {}
                parent_best_similarity[pid] = similarity_score
                parent_first_metadata[pid] = dict(metadata)

            chunk_index = metadata.get("chunk_index", 0)
            chunk_index = int(chunk_index)
            matched_by_parent[pid][chunk_index] = similarity_score
            raw_chunks_by_parent.setdefault(pid, {})[chunk_index] = {
                "id": raw_ids[i] if i < len(raw_ids) else None,
                "document": search_results["documents"][i],
                "metadata": metadata,
                "chunk_index": chunk_index,
            }
            if similarity_score > parent_best_similarity[pid]:
                parent_best_similarity[pid] = similarity_score

        if not parent_order:
            return []

        window_mode = not self._config.retrieval.retrieve_full_document_window
        before = max(0, self._config.retrieval.neighbor_chunks_before)
        after = max(0, self._config.retrieval.neighbor_chunks_after)

        per_parent_chunks = self.vector_db_service.get_chunks_by_parent_ids(
            parent_doc_ids=parent_order,
            chunks_per_parent=None,
        )

        aggregated_docs: List[Dict[str, Any]] = []
        for parent_doc_id in parent_order:
            chunk_data_list = per_parent_chunks.get(parent_doc_id, [])

            if not chunk_data_list:
                chunk_data = self.vector_db_service.get_by_solr_id(parent_doc_id)
                if chunk_data:
                    chunk_data_list = [
                        {
                            "id": chunk_data.get("id"),
                            "document": chunk_data["document"],
                            "metadata": chunk_data["metadata"],
                            "chunk_index": chunk_data["metadata"].get("chunk_index", 0),
                        }
                    ]

            if not chunk_data_list:
                chunk_data_list = list(
                    raw_chunks_by_parent.get(parent_doc_id, {}).values()
                )

            if not chunk_data_list:
                continue

            matched_chunks_map = matched_by_parent.get(parent_doc_id, {})

            if window_mode and matched_chunks_map:
                needed: set = set()
                for idx in matched_chunks_map.keys():
                    for d in range(-before, after + 1):
                        neighbor = idx + d
                        if neighbor >= 0:
                            needed.add(neighbor)
                chunk_data_list = [
                    c
                    for c in chunk_data_list
                    if int(c.get("chunk_index", 0)) in needed
                ]
                if not chunk_data_list:
                    chunk_data_list = per_parent_chunks.get(parent_doc_id, [])

            all_parent_chunks: List[Dict[str, Any]] = []
            for chunk_data in chunk_data_list:
                chunk_index = int(chunk_data.get("chunk_index", 0))
                chunk_similarity = matched_chunks_map.get(chunk_index)
                all_parent_chunks.append(
                    {
                        "content": chunk_data["document"],
                        "chunk_index": chunk_index,
                        "metadata": chunk_data["metadata"],
                        "similarity_score": chunk_similarity,
                        "is_matched": chunk_similarity is not None,
                        "is_first_chunk": chunk_index == 0,
                    }
                )

            all_parent_chunks.sort(key=lambda x: x["chunk_index"])

            total_chunks_expected = all_parent_chunks[0]["metadata"].get(
                "total_chunks", len(all_parent_chunks)
            )

            if len(all_parent_chunks) > 1:
                combined_content = "\n\n".join(
                    [
                        f"[Part {c['chunk_index'] + 1}/{total_chunks_expected}]\n{c['content']}"
                        for c in all_parent_chunks
                    ]
                )
            else:
                combined_content = all_parent_chunks[0]["content"]

            aggregated_docs.append(
                {
                    "content": combined_content,
                    "metadata": parent_first_metadata[parent_doc_id],
                    "similarity_score": parent_best_similarity[parent_doc_id],
                    "solr_id": parent_doc_id,
                    "num_chunks": len(all_parent_chunks),
                    "total_chunks_expected": total_chunks_expected,
                    "chunks": all_parent_chunks,
                }
            )

        aggregated_docs.sort(key=lambda x: x["similarity_score"], reverse=True)
        return aggregated_docs

    def _result_window_capacity(self) -> int:
        retrieval = self._config.retrieval
        window_pages = max(
            1,
            int(
                getattr(
                    retrieval,
                    "hybrid_result_window_pages",
                    _STABLE_PAGINATION_WINDOW_PAGES,
                )
            ),
        )
        page_size = max(
            1,
            int(getattr(retrieval, "default_page_size", 10)),
        )
        return page_size * window_pages

    def _fetch_hybrid_candidates(
        self,
        query_embedding: List[float],
        user_query: str,
        page_span: int,
        score_threshold: Optional[float],
        metadata_filters: Optional[Dict[str, Any]],
        title_lookup: bool = False,
    ) -> Tuple[
        Dict[str, Any],
        List[Dict[str, Any]],
        int,
        Dict[str, Dict[str, Any]],
    ]:
        retrieval = self._config.retrieval
        vector_limit = max(retrieval.hybrid_vector_results, page_span * 3)
        lexical_limit = max(retrieval.hybrid_bm25_results, page_span * 2)

        vector_results = self.vector_db_service.query(
            query_embedding=query_embedding,
            n_results=vector_limit,
            offset=0,
            score_threshold=score_threshold,
            metadata_filters=metadata_filters,
        )
        lexical_response = self.solr_service.keyword_search(
            query=user_query,
            num_results=lexical_limit,
            query_fields=(
                _TITLE_QUERY_FIELDS
                if title_lookup
                else retrieval.solr_bm25_query_fields
            ),
            metadata_filters=metadata_filters,
        )
        lexical_results = lexical_response.get("results") or []
        lexical_num_found = int(
            lexical_response.get("num_found")
            if lexical_response.get("num_found") is not None
            else len(lexical_results)
        )

        arms = {
            "dense": arm_status_from_result(vector_results, "documents"),
            "lexical": arm_status_from_result(lexical_response, "results"),
            "filter": not_run_arm(),
        }
        dense_returned = len(vector_results.get("documents") or [])
        arms["dense"]["saturated"] = dense_returned >= vector_limit
        arms["lexical"]["saturated"] = lexical_num_found > len(lexical_results)

        logger.info(
            "Hybrid search returned %d vector chunks and %d lexical Items%s",
            dense_returned,
            len(lexical_results),
            " from title lookup" if title_lookup else "",
        )
        return vector_results, lexical_results, lexical_num_found, arms

    def _rank_parents(
        self,
        vector_results: Dict[str, Any],
        lexical_results: List[Dict[str, Any]],
        *,
        apply_lexical_score_ratio: bool = True,
    ) -> Tuple[
        List[str],
        Dict[str, float],
        Dict[str, List[int]],
        List[Dict[str, Any]],
    ]:
        retrieval = self._config.retrieval

        parent_chunk_scores: Dict[str, List[float]] = {}
        parent_to_chunks: Dict[str, List[int]] = {}
        vector_metadatas = vector_results.get("metadatas") or []
        vector_scores = vector_results.get("similarity_scores") or []
        for index, metadata in enumerate(vector_metadatas):
            if index >= len(vector_scores):
                break
            parent_id = parent_from_metadata(metadata)
            if not parent_id:
                continue
            parent_to_chunks.setdefault(parent_id, []).append(index)
            parent_chunk_scores.setdefault(parent_id, []).append(
                float(vector_scores[index])
            )

        aggregation_strategy = retrieval.parent_aggregation_strategy
        aggregation_top_k = max(1, retrieval.parent_aggregation_top_k)
        dense_ranking_scores = {
            parent_id: aggregate_parent_score(
                scores, aggregation_strategy, aggregation_top_k
            )
            for parent_id, scores in parent_chunk_scores.items()
        }
        dense_gate_scores = {
            parent_id: max(scores)
            for parent_id, scores in parent_chunk_scores.items()
            if scores
        }

        dense_ranked = sorted(
            dense_ranking_scores,
            key=lambda parent_id: (
                -dense_ranking_scores[parent_id],
                parent_id,
            ),
        )
        dense_ranks = {
            parent_id: rank for rank, parent_id in enumerate(dense_ranked, 1)
        }

        minimum_ratio = retrieval.hybrid_bm25_min_score_ratio
        gated_lexical = lexical_results
        if (
            apply_lexical_score_ratio
            and minimum_ratio
            and minimum_ratio > 0
            and lexical_results
        ):
            top_score = max(float(row.get("score", 0.0)) for row in lexical_results)
            minimum_score = top_score * minimum_ratio
            gated_lexical = [
                row
                for row in lexical_results
                if float(row.get("score", 0.0)) >= minimum_score
            ]

        lexical_scores: Dict[str, float] = {}
        for row in gated_lexical:
            parent_id = str(row.get("doc_id") or "")
            if not parent_id:
                continue
            score = float(row.get("score", 0.0))
            lexical_scores[parent_id] = max(
                score,
                lexical_scores.get(parent_id, float("-inf")),
            )

        lexical_ranked = sorted(
            lexical_scores,
            key=lambda parent_id: (-lexical_scores[parent_id], parent_id),
        )
        lexical_ranks = {
            parent_id: rank for rank, parent_id in enumerate(lexical_ranked, 1)
        }

        rrf_k = retrieval.rrf_k
        rrf_scores: Dict[str, float] = {}
        for parent_id in set(dense_ranks) | set(lexical_ranks):
            score = 0.0
            if parent_id in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[parent_id])
            if parent_id in lexical_ranks:
                score += 1.0 / (rrf_k + lexical_ranks[parent_id])
            rrf_scores[parent_id] = score

        ranked_parents = sorted(
            rrf_scores,
            key=lambda parent_id: (
                -rrf_scores[parent_id],
                dense_ranks.get(parent_id, float("inf")),
                lexical_ranks.get(parent_id, float("inf")),
                parent_id,
            ),
        )

        parent_evidence: List[Dict[str, Any]] = []
        for parent_id in ranked_parents:
            arms: List[str] = []
            if parent_id in dense_ranks:
                arms.append("dense")
            if parent_id in lexical_ranks:
                arms.append("lexical")
            parent_evidence.append(
                {
                    "parent_id": parent_id,
                    "dense_score": dense_gate_scores.get(parent_id),
                    "dense_ranking_score": dense_ranking_scores.get(parent_id),
                    "dense_rank": dense_ranks.get(parent_id),
                    "lexical_score": lexical_scores.get(parent_id),
                    "lexical_rank": lexical_ranks.get(parent_id),
                    "rrf_score": rrf_scores[parent_id],
                    "arms": arms,
                }
            )

        return ranked_parents, rrf_scores, parent_to_chunks, parent_evidence

    def _materialize_parent_window(
        self,
        ranked_parent_ids: List[str],
        rrf_scores: Dict[str, float],
        parent_to_chunks: Dict[str, List[int]],
        lexical_parent_ids: Set[str],
        vector_results: Dict[str, Any],
        lexical_only_cap: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Set[str], bool]:
        retrieval = self._config.retrieval
        lexical_only = [
            parent_id
            for parent_id in ranked_parent_ids
            if parent_id not in parent_to_chunks
        ]
        lexical_cap = int(
            retrieval.bm25_only_parent_cap
            if lexical_only_cap is None
            else lexical_only_cap
        )
        lexical_was_capped = lexical_cap > 0 and len(lexical_only) > lexical_cap
        if lexical_cap > 0:
            lexical_only = lexical_only[:lexical_cap]

        allowed_lexical_only = set(lexical_only)
        eligible_parents = [
            parent_id
            for parent_id in ranked_parent_ids
            if parent_id in parent_to_chunks
            or parent_id in allowed_lexical_only
        ]

        documents = vector_results.get("documents") or []
        metadatas = vector_results.get("metadatas") or []
        ids = vector_results.get("ids") or []
        dense_chunks: Dict[str, List[Dict[str, Any]]] = {}
        for parent_id in eligible_parents:
            chunks: List[Dict[str, Any]] = []
            for chunk_index in parent_to_chunks.get(parent_id, []):
                if chunk_index >= len(documents) or chunk_index >= len(metadatas):
                    continue
                chunks.append(
                    {
                        "document": documents[chunk_index],
                        "metadata": metadatas[chunk_index],
                        "id": (
                            ids[chunk_index]
                            if chunk_index < len(ids)
                            else f"{parent_id}-candidate-{chunk_index}"
                        ),
                    }
                )
            if chunks:
                dense_chunks[parent_id] = chunks

        lexical_fallbacks = [
            parent_id
            for parent_id in eligible_parents
            if parent_id in lexical_parent_ids and parent_id not in dense_chunks
        ]
        parents_to_fetch = list(dict.fromkeys([*lexical_only, *lexical_fallbacks]))
        lexical_chunks = (
            self.vector_db_service.get_chunks_by_parent_ids(
                parent_doc_ids=parents_to_fetch,
                chunks_per_parent=retrieval.bm25_chunks_per_parent,
            )
            if parents_to_fetch
            else {}
        )

        materialized: List[Dict[str, Any]] = []
        unavailable: Set[str] = set()
        for parent_id in eligible_parents:
            chunks = dense_chunks.get(parent_id) or list(
                lexical_chunks.get(parent_id) or []
            )
            if not chunks:
                unavailable.add(parent_id)
                continue

            parent_documents: List[str] = []
            parent_scores: List[float] = []
            parent_metadatas: List[Dict[str, Any]] = []
            parent_ids: List[str] = []
            for chunk_number, chunk in enumerate(chunks):
                metadata = dict(chunk.get("metadata") or {})
                metadata.setdefault("parent_doc_id", parent_id)
                parent_documents.append(str(chunk.get("document") or ""))
                parent_scores.append(rrf_scores[parent_id])
                parent_metadatas.append(metadata)
                parent_ids.append(
                    str(
                        chunk.get("id")
                        or f"{parent_id}-materialized-{chunk_number}"
                    )
                )

            materialized.append(
                {
                    "parent_id": parent_id,
                    "documents": parent_documents,
                    "similarity_scores": parent_scores,
                    "metadatas": parent_metadatas,
                    "ids": parent_ids,
                }
            )

        return materialized, unavailable, lexical_was_capped

    @staticmethod
    def _flatten_parent_page(
        parent_page: List[Dict[str, Any]],
    ) -> Tuple[List[str], List[float], List[Dict[str, Any]], List[str]]:
        documents: List[str] = []
        scores: List[float] = []
        metadatas: List[Dict[str, Any]] = []
        ids: List[str] = []
        for parent in parent_page:
            documents.extend(parent["documents"])
            scores.extend(parent["similarity_scores"])
            metadatas.extend(parent["metadatas"])
            ids.extend(parent["ids"])
        return documents, scores, metadatas, ids

    @staticmethod
    def _window_evidence(
        parent_evidence: List[Dict[str, Any]],
        result_window: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        evidence_by_parent = {
            row["parent_id"]: row for row in parent_evidence
        }
        return [
            evidence_by_parent[parent["parent_id"]]
            for parent in result_window
            if parent["parent_id"] in evidence_by_parent
        ]

    def hybrid_search(
        self,
        query_embedding: List[float],
        user_query: str,
        n_results: int,
        offset: int = 0,
        score_threshold: Optional[float] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
        title_lookup: bool = False,
    ) -> Dict[str, Any]:
        capacity = self._result_window_capacity()
        (
            vector_results,
            lexical_results,
            lexical_num_found,
            arms,
        ) = self._fetch_hybrid_candidates(
            query_embedding=query_embedding,
            user_query=user_query,
            page_span=capacity,
            score_threshold=score_threshold,
            metadata_filters=metadata_filters,
            title_lookup=title_lookup,
        )
        (
            ranked_parents,
            rrf_scores,
            parent_to_chunks,
            parent_evidence,
        ) = self._rank_parents(
            vector_results,
            lexical_results,
            apply_lexical_score_ratio=not title_lookup,
        )

        lexical_parent_ids = {
            row["parent_id"]
            for row in parent_evidence
            if "lexical" in row["arms"]
        }
        if title_lookup:
            ranked_parents = [
                parent_id
                for parent_id in ranked_parents
                if parent_id in lexical_parent_ids
            ]
            parent_evidence = [
                row
                for row in parent_evidence
                if row["parent_id"] in lexical_parent_ids
            ]
        materialized, unavailable, lexical_was_capped = (
            self._materialize_parent_window(
                ranked_parent_ids=ranked_parents,
                rrf_scores=rrf_scores,
                parent_to_chunks=parent_to_chunks,
                lexical_parent_ids=lexical_parent_ids,
                vector_results=vector_results,
                lexical_only_cap=capacity if title_lookup else None,
            )
        )

        if unavailable:
            if any(parent_id in parent_to_chunks for parent_id in unavailable):
                arms["dense"] = {
                    **arms["dense"],
                    "status": "error",
                    "error": {
                        "type": "ParentMaterializationError",
                        "message": "Dense candidates could not be materialized",
                    },
                }
            if any(parent_id not in parent_to_chunks for parent_id in unavailable):
                arms["lexical"] = {
                    **arms["lexical"],
                    "status": "error",
                    "error": {
                        "type": "ParentMaterializationError",
                        "message": "Lexical candidates could not be materialized",
                    },
                }

        window_was_truncated = len(materialized) > capacity
        result_window = materialized[:capacity]
        retrieval_arm_error = (
            arms["lexical"].get("status") == "error"
            if title_lookup
            else any(arm.get("status") == "error" for arm in arms.values())
        )
        approximate = bool(
            (arms["dense"].get("saturated") and not title_lookup)
            or arms["lexical"].get("saturated")
            or lexical_was_capped
            or unavailable
            or window_was_truncated
            or retrieval_arm_error
        )

        parent_page = result_window[offset : offset + n_results]
        served_parent_ids = [parent["parent_id"] for parent in parent_page]
        documents, scores, metadatas, ids = self._flatten_parent_page(parent_page)
        retrieval_evidence = {
            "mode": SEARCH_MODE_TITLE_LOOKUP if title_lookup else "hybrid",
            "arms": arms,
            "parents": self._window_evidence(parent_evidence, result_window),
            "served_parent_ids": served_parent_ids,
        }
        result = hybrid_search_results(
            offset=offset,
            limit=n_results,
            total_parents=len(result_window),
            bm25_num_found=lexical_num_found,
            documents=documents,
            similarity_scores=scores,
            metadatas=metadatas,
            ids=ids,
            retrieval_evidence=retrieval_evidence,
        )
        result["total_results_is_approximate"] = approximate
        return result

    def vector_search(
        self,
        query_embedding: List[float],
        n_results: int,
        offset: int = 0,
        score_threshold: Optional[float] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Serve vector-only results through the same stable Item window."""

        retrieval = self._config.retrieval
        capacity = self._result_window_capacity()
        candidate_limit = max(retrieval.hybrid_vector_results, capacity * 3)
        vector_results = self.vector_db_service.query(
            query_embedding=query_embedding,
            n_results=candidate_limit,
            offset=0,
            score_threshold=score_threshold,
            metadata_filters=metadata_filters,
        )
        arms = {
            "dense": arm_status_from_result(vector_results, "documents"),
            "lexical": not_run_arm(),
            "filter": not_run_arm(),
        }
        dense_returned = len(vector_results.get("documents") or [])
        arms["dense"]["saturated"] = dense_returned >= candidate_limit

        (
            ranked_parents,
            rrf_scores,
            parent_to_chunks,
            parent_evidence,
        ) = self._rank_parents(vector_results, [])

        if getattr(retrieval, "use_gap_based_cutoff", False) and ranked_parents:
            dense_scores = {
                row["parent_id"]: float(row["dense_ranking_score"])
                for row in parent_evidence
                if row.get("dense_ranking_score") is not None
            }
            best_score = max(dense_scores.values())
            cutoff = best_score * float(
                getattr(retrieval, "gap_based_cutoff_ratio", 0.75)
            )
            ranked_parents = [
                parent_id
                for parent_id in ranked_parents
                if dense_scores.get(parent_id, 0.0) >= cutoff
            ]

        materialized, unavailable, _ = self._materialize_parent_window(
            ranked_parent_ids=ranked_parents,
            rrf_scores=rrf_scores,
            parent_to_chunks=parent_to_chunks,
            lexical_parent_ids=set(),
            vector_results=vector_results,
        )
        if unavailable:
            arms["dense"] = {
                **arms["dense"],
                "status": "error",
                "error": {
                    "type": "ParentMaterializationError",
                    "message": "Dense candidates could not be materialized",
                },
            }

        window_was_truncated = len(materialized) > capacity
        result_window = materialized[:capacity]
        approximate = bool(
            arms["dense"].get("saturated")
            or unavailable
            or window_was_truncated
            or arms["dense"].get("status") == "error"
        )

        parent_page = result_window[offset : offset + n_results]
        served_parent_ids = [parent["parent_id"] for parent in parent_page]
        documents, scores, metadatas, ids = self._flatten_parent_page(parent_page)
        retrieval_evidence = {
            "mode": "dense",
            "arms": arms,
            "parents": self._window_evidence(parent_evidence, result_window),
            "served_parent_ids": served_parent_ids,
        }
        result = hybrid_search_results(
            offset=offset,
            limit=n_results,
            total_parents=len(result_window),
            bm25_num_found=0,
            documents=documents,
            similarity_scores=scores,
            metadatas=metadatas,
            ids=ids,
            retrieval_evidence=retrieval_evidence,
        )
        result["total_results_is_approximate"] = approximate
        return result
