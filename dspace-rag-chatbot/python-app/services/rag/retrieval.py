from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple
from services.container import ServiceContainer
from services.rag.base import RagComponent
from services.rag.gating import arm_status_from_result, not_run_arm
from services.rag.scoring import (
    aggregate_parent_score,
    hybrid_search_results,
    parent_from_metadata,
    trim_parents_by_score_gap,
)

logger = logging.getLogger(__name__)

_STABLE_PAGINATION_WINDOW_PAGES = 3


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

    def _fetch_hybrid_candidates(
        self,
        query_embedding: List[float],
        user_query: str,
        page_span: int,
        score_threshold: Optional[float],
        metadata_filters: Optional[Dict[str, Any]],
    ) -> Tuple[
        Dict[str, Any],
        List[Dict[str, Any]],
        int,
        Dict[str, Dict[str, Any]],
    ]:
        retrieval = self._config.retrieval
        candidate_vector = max(
            retrieval.hybrid_vector_results,
            page_span * 3,
            self.vector_db_service.get_count(),
        )
        candidate_bm25 = max(retrieval.hybrid_bm25_results, page_span * 2)

        vector_results = self.vector_db_service.query(
            query_embedding=query_embedding,
            n_results=candidate_vector,
            offset=0,
            score_threshold=score_threshold,
            metadata_filters=metadata_filters,
        )

        bm25_response = self.solr_service.keyword_search(
            query=user_query,
            num_results=candidate_bm25,
            query_fields=retrieval.solr_bm25_query_fields,
            metadata_filters=metadata_filters,
        )
        bm25_results = bm25_response.get("results") or []
        bm25_num_found = int(
            bm25_response.get("num_found")
            if bm25_response.get("num_found") is not None
            else len(bm25_results)
        )
        if bm25_num_found > candidate_bm25:
            candidate_bm25 = bm25_num_found
            bm25_response = self.solr_service.keyword_search(
                query=user_query,
                num_results=candidate_bm25,
                query_fields=retrieval.solr_bm25_query_fields,
                metadata_filters=metadata_filters,
            )
            bm25_results = bm25_response.get("results") or []
            bm25_num_found = int(
                bm25_response.get("num_found")
                if bm25_response.get("num_found") is not None
                else len(bm25_results)
            )
        arm_status = {
            "dense": arm_status_from_result(vector_results, "documents"),
            "lexical": arm_status_from_result(bm25_response, "results"),
            "filter": not_run_arm(),
        }

        logger.info(
            "Hybrid search: %d vector chunks, %d BM25 docs (num_found=%d)",
            len(vector_results.get("documents") or []),
            len(bm25_results),
            bm25_num_found,
        )
        return vector_results, bm25_results, bm25_num_found, arm_status

    def _rank_parents(
        self,
        vector_results: Dict[str, Any],
        bm25_results: List[Dict[str, Any]],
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
        for i, metadata in enumerate(vector_metadatas):
            if i >= len(vector_scores):
                break
            pid = parent_from_metadata(metadata)
            if not pid:
                continue
            parent_to_chunks.setdefault(pid, []).append(i)
            parent_chunk_scores.setdefault(pid, []).append(
                float(vector_scores[i])
            )

        strategy = retrieval.parent_aggregation_strategy
        top_k = max(1, retrieval.parent_aggregation_top_k)
        parent_vector_score = {
            pid: aggregate_parent_score(scores, strategy, top_k)
            for pid, scores in parent_chunk_scores.items()
        }
        parent_dense_gate_score = {
            pid: max(scores) for pid, scores in parent_chunk_scores.items() if scores
        }

        vector_ranked = sorted(
            parent_vector_score.keys(),
            key=lambda parent: (
                -parent_vector_score[parent],
                str(parent),
            ),
        )
        vector_rank_map = {pid: rank for rank, pid in enumerate(vector_ranked, 1)}

        #TODO: check this, will be reworked probably
        min_ratio = retrieval.hybrid_bm25_min_score_ratio
        gated_bm25 = bm25_results
        if min_ratio and min_ratio > 0 and bm25_results:
            top_bm25 = max(float(r.get("score", 0.0)) for r in bm25_results)
            cutoff = top_bm25 * min_ratio
            gated_bm25 = [
                r for r in bm25_results if float(r.get("score", 0.0)) >= cutoff
            ]
        gated_bm25 = sorted(
            gated_bm25,
            key=lambda result: (
                -float(result.get("score", 0.0)),
                str(result["doc_id"]),
            ),
        )
        bm25_rank_map = {
            r["doc_id"]: rank for rank, r in enumerate(gated_bm25, 1)
        }
        bm25_score_map = {
            str(r["doc_id"]): float(r.get("score", 0.0)) for r in gated_bm25
        }

        k = retrieval.rrf_k
        all_parent_ids = set(vector_rank_map.keys()) | set(bm25_rank_map.keys())
        doc_rrf_scores: Dict[str, float] = {}
        for parent_id in all_parent_ids:
            rrf = 0.0
            if parent_id in vector_rank_map:
                rrf += 1.0 / (k + vector_rank_map[parent_id])
            if parent_id in bm25_rank_map:
                rrf += 1.0 / (k + bm25_rank_map[parent_id])
            doc_rrf_scores[parent_id] = rrf

        ranked_parents = sorted(
            doc_rrf_scores,
            key=lambda parent: (
                -doc_rrf_scores[parent],
                vector_rank_map.get(parent, float("inf")),
                bm25_rank_map.get(parent, float("inf")),
                str(parent),
            ),
        )

        sorted_parents = ranked_parents
        gap_ratio = retrieval.hybrid_parent_gap_cutoff_ratio
        if gap_ratio and gap_ratio > 0 and len(sorted_parents) > 1:
            sorted_parents = trim_parents_by_score_gap(
                sorted_parents, doc_rrf_scores, gap_ratio
            )

        parent_evidence: List[Dict[str, Any]] = []
        for parent_id in ranked_parents:
            arms: List[str] = []
            if parent_id in vector_rank_map:
                arms.append("dense")
            if parent_id in bm25_rank_map:
                arms.append("lexical")
            parent_evidence.append(
                {
                    "parent_id": parent_id,
                    "dense_score": parent_dense_gate_score.get(parent_id),
                    "dense_ranking_score": parent_vector_score.get(parent_id),
                    "dense_rank": vector_rank_map.get(parent_id),
                    "lexical_score": bm25_score_map.get(parent_id),
                    "lexical_rank": bm25_rank_map.get(parent_id),
                    "rrf_score": doc_rrf_scores[parent_id],
                    "arms": arms,
                }
            )

        return sorted_parents, doc_rrf_scores, parent_to_chunks, parent_evidence

    def _assemble_hybrid_page(
        self,
        page_parents: List[str],
        doc_rrf_scores: Dict[str, float],
        parent_to_chunks: Dict[str, List[int]],
        vector_results: Dict[str, Any],
    ) -> Tuple[List[str], List[float], List[Dict[str, Any]], List[str]]:
        retrieval = self._config.retrieval

        bm25_only_parents: List[str] = [
            pid for pid in page_parents if pid not in parent_to_chunks
        ]
        cap = retrieval.bm25_only_parent_cap
        if cap > 0 and len(bm25_only_parents) > cap:
            logger.info(
                "BM25-only parents on this page (%d) exceed cap (%d); "
                "chunks will only be fetched for the first %d",
                len(bm25_only_parents),
                cap,
                cap,
            )
            bm25_only_parents = bm25_only_parents[:cap]

        bm25_only_chunks = self.vector_db_service.get_chunks_by_parent_ids(
            parent_doc_ids=bm25_only_parents,
            chunks_per_parent=retrieval.bm25_chunks_per_parent,
        )

        all_documents: List[str] = []
        all_scores: List[float] = []
        all_metadatas: List[Dict[str, Any]] = []
        all_ids: List[str] = []

        for parent_id in page_parents:
            rrf_score = doc_rrf_scores[parent_id]
            if parent_id in parent_to_chunks:
                for chunk_idx in parent_to_chunks[parent_id]:
                    documents = vector_results.get("documents") or []
                    metadatas = vector_results.get("metadatas") or []
                    ids = vector_results.get("ids") or []
                    if (
                        chunk_idx >= len(documents)
                        or chunk_idx >= len(metadatas)
                        or chunk_idx >= len(ids)
                    ):
                        continue
                    all_documents.append(documents[chunk_idx])
                    all_scores.append(rrf_score)
                    all_metadatas.append(metadatas[chunk_idx])
                    all_ids.append(ids[chunk_idx])
            elif parent_id in bm25_only_chunks:
                for chunk in bm25_only_chunks[parent_id]:
                    all_documents.append(chunk["document"])
                    all_scores.append(rrf_score)
                    all_metadatas.append(chunk["metadata"])
                    all_ids.append(chunk["id"])

        return all_documents, all_scores, all_metadatas, all_ids

    def hybrid_search(
        self,
        query_embedding: List[float],
        user_query: str,
        n_results: int,
        offset: int = 0,
        score_threshold: Optional[float] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        page_span = n_results * _STABLE_PAGINATION_WINDOW_PAGES
        (
            vector_results,
            bm25_results,
            bm25_num_found,
            arm_status,
        ) = self._fetch_hybrid_candidates(
            query_embedding=query_embedding,
            user_query=user_query,
            page_span=page_span,
            score_threshold=score_threshold,
            metadata_filters=metadata_filters,
        )

        (
            sorted_parents,
            doc_rrf_scores,
            parent_to_chunks,
            parent_evidence,
        ) = self._rank_parents(vector_results, bm25_results)

        page_parents = sorted_parents[offset : offset + n_results]
        retrieval_evidence = {
            "mode": "hybrid",
            "arms": arm_status,
            "parents": parent_evidence,
            "served_parent_ids": page_parents,
        }
        if not page_parents:
            return hybrid_search_results(
                offset=offset,
                limit=n_results,
                total_parents=len(sorted_parents),
                bm25_num_found=bm25_num_found,
                retrieval_evidence=retrieval_evidence,
            )

        all_documents, all_scores, all_metadatas, all_ids = self._assemble_hybrid_page(
            page_parents=page_parents,
            doc_rrf_scores=doc_rrf_scores,
            parent_to_chunks=parent_to_chunks,
            vector_results=vector_results,
        )
        served_parent_ids = list(
            dict.fromkeys(
                parent
                for metadata in all_metadatas
                if (parent := parent_from_metadata(metadata))
            )
        )
        retrieval_evidence["served_parent_ids"] = served_parent_ids
        if page_parents and not served_parent_ids:
            if any(parent in parent_to_chunks for parent in page_parents):
                retrieval_evidence["arms"]["dense"] = {
                    **retrieval_evidence["arms"]["dense"],
                    "status": "error",
                    "error": {
                        "type": "ParentMaterializationError",
                        "message": "Dense candidates could not be materialized",
                    },
                }
            if any(parent not in parent_to_chunks for parent in page_parents):
                retrieval_evidence["arms"]["lexical"] = {
                    **retrieval_evidence["arms"]["lexical"],
                    "status": "error",
                    "error": {
                        "type": "ParentMaterializationError",
                        "message": "Lexical candidates could not be materialized",
                    },
                }

        return hybrid_search_results(
            offset=offset,
            limit=n_results,
            total_parents=len(sorted_parents),
            bm25_num_found=bm25_num_found,
            documents=all_documents,
            similarity_scores=all_scores,
            metadatas=all_metadatas,
            ids=all_ids,
            retrieval_evidence=retrieval_evidence,
        )
