from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from api.schemas import ChatResponse
from config.search_modes import SEARCH_MODE_SEMANTIC, SEARCH_MODE_TITLE_LOOKUP
from services.container import ServiceContainer
from services.rag.base import RagComponent
from services.rag.gating import GateThresholds, evaluate_search_gate
from services.rag.responses import (
    build_chat_response,
    query_embedding_error_response,
    query_generation_error_response,
    query_low_confidence_response,
    query_no_results_response,
    query_success_response,
    query_title_no_results_response,
)
from services.rag.retrieval import Retriever

logger = logging.getLogger(__name__)

class QueryPipeline(RagComponent):
    _REWRITE_WINDOW = 6

    def __init__(self, container: ServiceContainer) -> None:
        super().__init__(container)
        self._retriever = Retriever(container)

    def _resolve_page_params(
        self, page: int, page_size: Optional[int]
    ) -> Tuple[int, int]:
        retrieval = self._config.retrieval
        if page_size is None:
            page_size = retrieval.default_page_size
        page_size = min(page_size, retrieval.max_page_size)
        offset = (page - 1) * page_size
        return page_size, offset

    def _analyze_query(self, user_query: str) -> Dict[str, Any]:
        metadata_filters: Optional[Dict[str, Any]] = None
        retrieval_query = user_query
        search_mode = SEARCH_MODE_SEMANTIC

        if self.enable_metadata_filtering and self.query_analysis_service:
            query_analysis = self.query_analysis_service.analyze_query(user_query)
            analyzed_filters = query_analysis.get("filters")
            if isinstance(analyzed_filters, dict) and analyzed_filters:
                metadata_filters = analyzed_filters
                logger.info("Query analysis detected filters: %s", metadata_filters)

            analyzed_retrieval = query_analysis.get("retrieval_query")
            if isinstance(analyzed_retrieval, str):
                retrieval_query = analyzed_retrieval.strip()
            if query_analysis.get("search_mode") == SEARCH_MODE_TITLE_LOOKUP:
                search_mode = SEARCH_MODE_TITLE_LOOKUP
            if not metadata_filters and not retrieval_query:
                retrieval_query = user_query
                search_mode = SEARCH_MODE_SEMANTIC

            logger.info(
                "Retrieval query: %s (mode=%s)",
                retrieval_query,
                search_mode,
            )

        return {
            "metadata_filters": metadata_filters,
            "retrieval_query": retrieval_query,
            "search_mode": search_mode,
        }

    def _resolve_query_embedding(
        self, retrieval_query: str
    ) -> Optional[List[float]]:
        embedding_tag = (
            self.embedding_service.cache_tag()
            if hasattr(self.embedding_service, "cache_tag")
            else None
        )
        expected_dimension = getattr(
            self.embedding_service, "embedding_dimension", None
        )
        query_embedding = self.cache_service.get_embedding(
            retrieval_query,
            model_tag=embedding_tag,
            expected_dimension=expected_dimension,
        )
        if query_embedding:
            logger.debug("Embedding cache hit for: %s.", retrieval_query[:50])
            return query_embedding

        query_embedding = self.embedding_service.create_embedding(retrieval_query)
        if query_embedding:
            self.cache_service.set_embedding(
                retrieval_query, query_embedding, model_tag=embedding_tag
            )
        return query_embedding

    def _effective_threshold(
        self,
        metadata_filters: Optional[Dict[str, Any]],
        min_similarity: float,
    ) -> Optional[float]:
        retrieval = self._config.retrieval

        if metadata_filters:
            factor = max(0.0, retrieval.filter_threshold_factor)
            if factor == 0.0:
                logger.info(
                    "Filters present; threshold disabled (factor=0). was min=%s",
                    min_similarity,
                )
                return None
            effective_score_threshold = min_similarity * factor
            logger.info(
                "Filters present; softened threshold %s -> %s (factor=%.2f)",
                min_similarity,
                effective_score_threshold,
                factor,
            )
            return effective_score_threshold

        return min_similarity

    def _run_search(
        self,
        query_embedding: List[float],
        retrieval_query: str,
        page_size: int,
        offset: int,
        effective_score_threshold: Optional[float],
        metadata_filters: Optional[Dict[str, Any]],
        filter_only_search: bool,
        search_mode: str = SEARCH_MODE_SEMANTIC,
    ) -> Dict[str, Any]:
        if filter_only_search:
            logger.info("Using filter-only search (no semantic ranking)")
            return self.vector_db_service.query_by_filter(
                n_results=page_size,
                offset=offset,
                metadata_filters=metadata_filters,
            )

        if self.enable_hybrid_search:
            search_results = self._retriever.hybrid_search(
                query_embedding=query_embedding,
                user_query=retrieval_query,
                n_results=page_size,
                offset=offset,
                score_threshold=effective_score_threshold,
                metadata_filters=metadata_filters,
                title_lookup=search_mode == SEARCH_MODE_TITLE_LOOKUP,
            )
        else:
            search_results = self._retriever.vector_search(
                query_embedding=query_embedding,
                n_results=page_size,
                offset=offset,
                score_threshold=effective_score_threshold,
                metadata_filters=metadata_filters,
            )

        return search_results

    def _context_from_filter_only(
        self,
        search_results: Dict[str, Any],
        metadata_filters: Optional[Dict[str, Any]],
        offset: int,
        page_size: int,
    ) -> Tuple[List[Dict[str, Any]], int, bool, bool]:
        context_docs = self._retriever.aggregate_chunks_by_parent(search_results)

        if metadata_filters:
            total_matching_docs = (
                self.vector_db_service.count_parents_with_filter(metadata_filters)
                or len(context_docs)
            )
        else:
            total_matching_docs = len(context_docs)

        has_more_chunks = (offset + page_size) < total_matching_docs
        logger.info(
            "Filter-only: %d chunks -> %d parent docs, total_matching=%s, has_more=%s",
            len(search_results.get("documents") or []),
            len(context_docs),
            total_matching_docs,
            has_more_chunks,
        )
        return context_docs, total_matching_docs, has_more_chunks, False

    def _context_from_raw_chunks(
        self,
        search_results: Dict[str, Any],
        metadata_filters: Optional[Dict[str, Any]],
        offset: int,
        page_size: int,
    ) -> Tuple[List[Dict[str, Any]], int, bool, bool]:
        context_docs = []
        for i in range(len(search_results["documents"])):
            similarity_score = float(search_results["similarity_scores"][i])
            meta = search_results["metadatas"][i]
            context_docs.append(
                {
                    "content": search_results["documents"][i],
                    "metadata": meta,
                    "similarity_score": similarity_score,
                    "solr_id": meta.get("solr_id", ""),
                }
            )

        total_matching_docs = int(
            search_results.get("total_parents", len(context_docs))
        )
        has_more_chunks = (offset + page_size) < total_matching_docs
        return (
            context_docs,
            total_matching_docs,
            has_more_chunks,
            bool(search_results.get("total_results_is_approximate", False)),
        )

    def _assemble_context(
        self,
        search_results: Dict[str, Any],
        filter_only_search: bool,
        metadata_filters: Optional[Dict[str, Any]],
        offset: int,
        page_size: int,
    ) -> Tuple[List[Dict[str, Any]], int, bool, bool]:
        retrieval = self._config.retrieval

        if filter_only_search:
            return self._context_from_filter_only(
                search_results, metadata_filters, offset, page_size
            )

        if (
            "total_parents" in search_results
            or retrieval.retrieve_full_document_window
            or retrieval.neighbor_chunks_before
            or retrieval.neighbor_chunks_after
        ):
            context_docs = self._retriever.aggregate_chunks_by_parent(search_results)
            chunks_returned = len(search_results["documents"])

            if "total_parents" in search_results:
                total_matching_docs = int(search_results["total_parents"])
                total_is_approximate = bool(
                    search_results.get("total_results_is_approximate", False)
                )
            else:
                total_matching_docs = len(context_docs)
                total_is_approximate = False

            has_more_chunks = (offset + page_size) < total_matching_docs
            logger.info(
                "Aggregation: %d chunks -> %d docs (total=%d%s, has_more=%s)",
                chunks_returned,
                len(context_docs),
                total_matching_docs,
                " approx" if total_is_approximate else "",
                has_more_chunks,
            )
            return (
                context_docs,
                total_matching_docs,
                has_more_chunks,
                total_is_approximate,
            )

        return self._context_from_raw_chunks(
            search_results, metadata_filters, offset, page_size
        )

    def _generate_answer(
        self,
        user_query: str,
        context_docs: List[Dict[str, Any]],
        total_matching_docs: int,
        page: int,
    ) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
        if page != 1:
            return f"Showing page {page} of results for your query.", []

        prepared_request = self.openai_service.build_rag_request(
            query=user_query,
            context_documents=context_docs,
            total_docs_found=total_matching_docs,
        )
        request_hash = self._hash_answer_request(prepared_request)
        response_payload = self.cache_service.get_rag_answer(request_hash)
        answer_cache_hit = response_payload is not None
        if answer_cache_hit:
            logger.debug("RAG answer cache hit for request %s", request_hash[:12])
        else:
            response_payload = self.openai_service.generate_rag_response(
                query=user_query,
                context_documents=context_docs,
                total_docs_found=total_matching_docs,
                prepared_request=prepared_request,
            )
        if not response_payload:
            return None

        if isinstance(response_payload, dict):
            response = response_payload.get("answer", "")
            citations = response_payload.get("citations", []) or []
        else:
            response = response_payload
            citations = []

        if not isinstance(response, str) or not response.strip():
            return None
        if not isinstance(citations, list):
            citations = []

        if not answer_cache_hit:
            self.cache_service.set_rag_answer(
                request_hash,
                {"answer": response, "citations": citations},
            )

        return response, citations

    def _hash_answer_request(self, request: Dict[str, Any]) -> str:
        request_json = json.dumps(
            request,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(request_json.encode("utf-8")).hexdigest()

    def _evaluate_gate(
        self,
        context_docs: List[Dict[str, Any]],
        search_results: Dict[str, Any],
        query_text: str,
        metadata_filters: Optional[Dict[str, Any]],
        filter_only_search: bool,
        *,
        hybrid_enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        result = evaluate_search_gate(
            search_results=search_results,
            context_docs=context_docs,
            query_text=query_text,
            thresholds=GateThresholds.from_config(self._config.retrieval),
            metadata_filters=metadata_filters,
            exact_metadata_fields=self._fields.exact_metadata_match_fields,
            filter_only=filter_only_search,
            hybrid_enabled=(
                self.enable_hybrid_search
                if hybrid_enabled is None
                else hybrid_enabled
            ),
            require_materialized_context=True,
        )
        logger.info(
            "No-answer evidence gate: decision=%s reason=%s degraded=%s",
            result["decision"],
            result["reason"],
            result["degraded"],
        )
        return result

    @staticmethod
    def _retrieval_error_response(
        user_query: str,
        page: int,
        page_size: int,
        gate_result: Dict[str, Any],
        *,
        total_matching_docs: int = 0,
        total_is_approximate: bool = False,
    ) -> ChatResponse:
        error_arms = ", ".join(gate_result.get("error_arms") or []) or "retrieval"
        return build_chat_response(
            user_query=user_query,
            page=page,
            page_size=page_size,
            success=False,
            response=(
                "The repository search could not be completed. Please try "
                "again later."
            ),
            no_answer=False,
            error=f"Retrieval service error ({error_arms})",
            total_results=total_matching_docs,
            total_results_is_approximate=total_is_approximate,
        )

    def _retrieve_and_evaluate_gate(
        self,
        user_query: str,
        *,
        page: int,
        page_size: Optional[int],
    ) -> Dict[str, Any]:
        resolved_page_size, offset = self._resolve_page_params(page, page_size)
        analysis = self._analyze_query(user_query)
        metadata_filters = analysis["metadata_filters"]
        retrieval_query = str(analysis["retrieval_query"] or "")
        requested_search_mode = str(
            analysis.get("search_mode") or SEARCH_MODE_SEMANTIC
        )
        search_mode = (
            SEARCH_MODE_TITLE_LOOKUP
            if requested_search_mode == SEARCH_MODE_TITLE_LOOKUP
            and self.enable_hybrid_search
            else SEARCH_MODE_SEMANTIC
        )
        if (
            requested_search_mode == SEARCH_MODE_TITLE_LOOKUP
            and search_mode == SEARCH_MODE_SEMANTIC
        ):
            logger.info(
                "Title lookup requested while hybrid search is disabled; "
                "preserving vector-only semantic behavior"
            )
        search_query = retrieval_query.strip() or user_query
        filter_only_search = bool(metadata_filters and not retrieval_query.strip())
        requires_embedding = not filter_only_search
        query_embedding = None
        if requires_embedding:
            query_embedding = self._resolve_query_embedding(search_query)
            if not query_embedding:
                return {
                    "user_query": user_query,
                    "page": page,
                    "page_size": resolved_page_size,
                    "execution_error": "embedding_error",
                    "search_results": {},
                    "context_docs": [],
                    "gate_result": None,
                    "total_matching_docs": 0,
                    "has_more_chunks": False,
                    "total_is_approximate": False,
                    "search_mode": search_mode,
                }

        min_similarity = self._config.get_min_similarity_score()
        effective_score_threshold = self._effective_threshold(
            metadata_filters, min_similarity
        )
        search_results = self._run_search(
            query_embedding=query_embedding or [],
            retrieval_query=search_query,
            page_size=resolved_page_size,
            offset=offset,
            effective_score_threshold=effective_score_threshold,
            metadata_filters=metadata_filters,
            filter_only_search=filter_only_search,
            search_mode=search_mode,
        )

        context_docs: List[Dict[str, Any]] = []
        total_matching_docs = 0
        has_more_chunks = False
        total_is_approximate = False
        if search_results or filter_only_search:
            (
                context_docs,
                total_matching_docs,
                has_more_chunks,
                total_is_approximate,
            ) = self._assemble_context(
                search_results=search_results,
                filter_only_search=filter_only_search,
                metadata_filters=metadata_filters,
                offset=offset,
                page_size=resolved_page_size,
            )

        gate_result = self._evaluate_gate(
            context_docs=context_docs,
            search_results=search_results,
            query_text=search_query,
            metadata_filters=metadata_filters,
            filter_only_search=filter_only_search,
        )
        return {
            "user_query": user_query,
            "page": page,
            "page_size": resolved_page_size,
            "execution_error": None,
            "search_results": search_results,
            "context_docs": context_docs,
            "gate_result": gate_result,
            "total_matching_docs": total_matching_docs,
            "has_more_chunks": has_more_chunks,
            "total_is_approximate": total_is_approximate,
            "search_mode": search_mode,
        }

    def _rewrite_standalone_query(
        self,
        messages: List[Dict[str, str]],
        fallback: str,
    ) -> str:
        user_turns = [
            m for m in messages if m.get("role") == "user" and m.get("content")
        ]
        if not user_turns:
            return fallback
        if len(user_turns) == 1:
            return user_turns[0]["content"]

        window = messages[-self._REWRITE_WINDOW :]
        system_prompt = (
            "You rewrite the latest user message in a multi-turn chat as a "
            "standalone search query. Use the conversation history only to "
            "resolve anaphora (pronouns, 'that paper', 'they') and implicit "
            "topic. Keep named entities, dates, and filter terms intact, and "
            "write the result in the language of the latest user message.\n"
            "Output only the rewritten query - no commentary, no punctuation "
            "padding.\nIf the latest message is already self-contained, return "
            "it unchanged."
        )

        normalized_history = [
            {
                "role": str(message.get("role", "")),
                "content": str(message.get("content", "")),
            }
            for message in window
        ]
        history_json = json.dumps(
            normalized_history,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        prompt_fingerprint = hashlib.sha256(
            system_prompt.encode("utf-8")
        ).hexdigest()[:16]
        model_tag = (
            f"chat-rewrite-{self._config.llm.openai_query_analysis_model}-"
            f"w{self._REWRITE_WINDOW}-{prompt_fingerprint}"
        )
        cached = self.cache_service.get_chat_rewrite(
            history_json, model_tag=model_tag
        )
        if cached is not None:
            return cached

        chat_messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]
        chat_messages.extend(normalized_history)
        chat_messages.append(
            {
                "role": "user",
                "content": "Rewrite my latest message as a standalone search query.",
            }
        )

        try:
            response = self.openai_service.client.chat.completions.create(
                model=self._config.llm.openai_query_analysis_model,
                messages=chat_messages,
                temperature=0.0,
                max_tokens=128,
            )
            rewritten = (response.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.warning("Multi-turn rewrite failed (%s); using latest turn", exc)
            return user_turns[-1]["content"]

        if not rewritten:
            return user_turns[-1]["content"]

        self.cache_service.set_chat_rewrite(
            history_json, rewritten, model_tag=model_tag
        )

        logger.info(
            "Multi-turn rewrite: %r -> %r", user_turns[-1]["content"], rewritten
        )
        return rewritten

    def query(
        self,
        user_query: str,
        page: int = 1,
        page_size: Optional[int] = None,
        messages: Optional[List[Dict[str, str]]] = None,
    ) -> ChatResponse:
        if messages:
            user_query = self._rewrite_standalone_query(messages, user_query)

        prepared = self._retrieve_and_evaluate_gate(
            user_query,
            page=page,
            page_size=page_size,
        )
        page_size = prepared["page_size"]
        if prepared["execution_error"] == "embedding_error":
            return query_embedding_error_response(user_query, page, page_size)

        search_results = prepared["search_results"]
        context_docs = prepared["context_docs"]
        gate_result = prepared["gate_result"]

        if not search_results.get("documents"):
            if gate_result["decision"] == "retrieval_error":
                return self._retrieval_error_response(
                    user_query,
                    page,
                    page_size,
                    gate_result,
                    total_matching_docs=prepared["total_matching_docs"],
                    total_is_approximate=prepared["total_is_approximate"],
                )
            if (
                prepared.get("search_mode") == SEARCH_MODE_TITLE_LOOKUP
                and page == 1
            ):
                return query_title_no_results_response(
                    user_query,
                    page,
                    page_size,
                )
            return query_no_results_response(
                user_query,
                page,
                page_size,
                total_matching_docs=prepared["total_matching_docs"],
                total_is_approximate=prepared["total_is_approximate"],
            )

        if gate_result["decision"] == "retrieval_error":
            return self._retrieval_error_response(
                user_query,
                page,
                page_size,
                gate_result,
                total_matching_docs=prepared["total_matching_docs"],
                total_is_approximate=prepared["total_is_approximate"],
            )

        total_matching_docs = prepared["total_matching_docs"]
        has_more_chunks = prepared["has_more_chunks"]
        total_is_approximate = prepared["total_is_approximate"]
        if gate_result["decision"] == "refuse":
            return query_low_confidence_response(
                user_query=user_query,
                page=page,
                page_size=page_size,
                context_docs=context_docs,
                total_matching_docs=total_matching_docs,
                has_more_chunks=has_more_chunks,
                total_is_approximate=total_is_approximate,
            )

        answer_result = self._generate_answer(
            user_query, context_docs, total_matching_docs, page
        )
        if answer_result is None:
            return query_generation_error_response(
                user_query=user_query,
                page=page,
                page_size=page_size,
                context_docs=context_docs,
                total_matching_docs=total_matching_docs,
                has_more_chunks=has_more_chunks,
                total_is_approximate=total_is_approximate,
            )

        response, citations = answer_result
        return query_success_response(
            user_query=user_query,
            page=page,
            page_size=page_size,
            response=response,
            context_docs=context_docs,
            total_matching_docs=total_matching_docs,
            citations=citations,
            has_more_chunks=has_more_chunks,
            total_is_approximate=total_is_approximate,
        )
