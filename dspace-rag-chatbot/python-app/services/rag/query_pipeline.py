import logging
from typing import Any, Dict, List, Optional, Tuple
from __future__ import annotations
from api.schemas import ChatResponse
from services.container import ServiceContainer
from services.rag.base import RagComponent
from services.rag.responses import (
    query_embedding_error_response,
    query_generation_error_response,
    query_low_confidence_response,
    query_no_results_response,
    query_success_response,
)
from services.rag.retrieval import Retriever
from services.rag.scoring import apply_gap_based_cutoff

logger = logging.getLogger(__name__)


class QueryPipeline(RagComponent):
    _REWRITE_WINDOW = 6  # TODO: extract to config: last N turns kept as context for the rewrite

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

    def _analyze_query(
        self, user_query: str
    ) -> Tuple[Optional[Dict[str, Any]], str, bool]:
        metadata_filters = None
        semantic_query = user_query
        use_semantic_ranking = True

        if self.enable_metadata_filtering and self.query_analysis_service:
            query_analysis = self.query_analysis_service.analyze_query(user_query)

            if query_analysis.get("has_filters", False):
                metadata_filters = query_analysis.get("filters", {})
                use_semantic_ranking = query_analysis.get("use_semantic_ranking", True)

                logger.info("Query analysis detected filters: %s", metadata_filters)
                logger.info("Use semantic ranking: %s", use_semantic_ranking)

            if query_analysis.get("confidence", 0) >= 0.6:
                analyzed_semantic = query_analysis.get("semantic_query", "")
                if isinstance(analyzed_semantic, str):
                    if analyzed_semantic.strip():
                        semantic_query = analyzed_semantic.strip()
                    elif metadata_filters and not use_semantic_ranking:
                        semantic_query = ""

            logger.info("Semantic query: %s", semantic_query)

        return metadata_filters, semantic_query, use_semantic_ranking

    def _resolve_query_embedding(
        self, semantic_query: str
    ) -> Optional[List[float]]:
        embedding_tag = (
            self.embedding_service.cache_tag()
            if hasattr(self.embedding_service, "cache_tag")
            else None
        )
        query_embedding = self.cache_service.get_embedding(
            semantic_query, model_tag=embedding_tag
        )
        if query_embedding:
            logger.debug("Embedding cache hit for: %s.", semantic_query[:50])
            return query_embedding

        query_embedding = self.embedding_service.create_embedding(semantic_query)
        if query_embedding:
            self.cache_service.set_embedding(
                semantic_query, query_embedding, model_tag=embedding_tag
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
        semantic_query: str,
        page_size: int,
        offset: int,
        effective_score_threshold: Optional[float],
        metadata_filters: Optional[Dict[str, Any]],
        use_semantic_ranking: bool,
    ) -> Tuple[Dict[str, Any], bool]:
        retrieval = self._config.retrieval

        if metadata_filters and not use_semantic_ranking:
            logger.info("Using filter-only search (no semantic ranking)")
            search_results = self.vector_db_service.query_by_filter(
                n_results=page_size,
                offset=offset,
                metadata_filters=metadata_filters,
            )
            return search_results, True

        if self.enable_hybrid_search:
            search_results = self._retriever.hybrid_search(
                query_embedding=query_embedding,
                user_query=semantic_query,
                n_results=page_size,
                offset=offset,
                score_threshold=effective_score_threshold,
                metadata_filters=metadata_filters,
            )
        else:
            search_results = self.vector_db_service.query(
                query_embedding=query_embedding,
                n_results=page_size,
                offset=offset,
                score_threshold=effective_score_threshold,
                metadata_filters=metadata_filters,
            )

        if retrieval.use_gap_based_cutoff and search_results.get("documents"):
            search_results = apply_gap_based_cutoff(
                search_results, ratio=retrieval.gap_based_cutoff_ratio
            )

        return search_results, False

    def _context_from_filter_only(
        self,
        search_results: Dict[str, Any],
        metadata_filters: Optional[Dict[str, Any]],
        offset: int,
    ) -> Tuple[List[Dict[str, Any]], int, bool, bool]:
        context_docs = self._retriever.aggregate_chunks_by_parent(search_results)

        if metadata_filters:
            total_matching_docs = (
                self.vector_db_service.count_parents_with_filter(metadata_filters)
                or len(context_docs)
            )
        else:
            total_matching_docs = len(context_docs)

        has_more_chunks = (offset + len(context_docs)) < total_matching_docs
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

        total_matching_docs = (
            self.vector_db_service.count_with_filter(metadata_filters)
            or len(context_docs)
        )
        has_more_chunks = (offset + len(context_docs)) < total_matching_docs
        return context_docs, total_matching_docs, has_more_chunks, False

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
                search_results, metadata_filters, offset
            )

        if (
            retrieval.retrieve_full_document_window
            or retrieval.neighbor_chunks_before
            or retrieval.neighbor_chunks_after
        ):
            context_docs = self._retriever.aggregate_chunks_by_parent(search_results)
            chunks_returned = len(search_results["documents"])

            if "total_parents" in search_results:
                total_matching_docs = int(search_results["total_parents"])
                candidate_pool_size = max(
                    retrieval.hybrid_vector_results,
                    (offset + page_size) * 3,
                )
                total_is_approximate = total_matching_docs >= candidate_pool_size
            else:
                total_matching_docs = (
                    self.vector_db_service.count_with_filter(metadata_filters)
                    or len(context_docs)
                )
                total_is_approximate = False

            has_more_chunks = (offset + len(context_docs)) < total_matching_docs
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
            search_results, metadata_filters, offset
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

        response_payload = self.openai_service.generate_rag_response(
            query=user_query,
            context_documents=context_docs,
            total_docs_found=total_matching_docs,
        )
        if not response_payload:
            return None

        if isinstance(response_payload, dict):
            response = response_payload.get("answer", "")
            citations = response_payload.get("citations", []) or []
        else:
            response = response_payload
            citations = []

        return response, citations

    def _is_low_confidence(
        self,
        context_docs: List[Dict[str, Any]],
        search_results: Dict[str, Any],
    ) -> bool:
        if not context_docs:
            return True
        retrieval = self._config.retrieval

        #TODO: this will probably be changed or even deleted since it's not gettign the wanted results always.
        #needs more testing!
        if self.enable_hybrid_search:
            rrf_threshold = retrieval.no_answer_rrf_threshold
            if rrf_threshold is not None and rrf_threshold > 0:
                scores = search_results.get("similarity_scores") or []
                if scores:
                    top_rrf = max(float(s) for s in scores)
                    if top_rrf < rrf_threshold:
                        logger.debug(
                            "no-answer gate: top RRF %.4f < threshold %.4f",
                            top_rrf,
                            rrf_threshold,
                        )
                        return True
            return False

        threshold = retrieval.no_answer_threshold
        if threshold and threshold > 0:
            top = max(
                (float(d.get("similarity_score") or 0.0) for d in context_docs),
                default=0.0,
            )
            if top < threshold:
                logger.debug(
                    "no-answer gate: top similarity %.4f < threshold %.4f",
                    top,
                    threshold,
                )
                return True
        return False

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
        cache_key_basis = "\n".join(
            f"{m.get('role', '')}:{m.get('content', '')}" for m in window
        )

        model_tag = f"chat-rewrite-{self._config.llm.openai_query_analysis_model}"
        if self.cache_service and hasattr(self.cache_service, "get_query_analysis"):
            cached = self.cache_service.get_query_analysis(
                cache_key_basis, model_tag=model_tag
            )
            if cached and cached.get("rewrite"):
                return str(cached["rewrite"])

        system_prompt = (
            "You rewrite the latest user message in a multi-turn chat as a "
            "standalone search query. Use the conversation history only to "
            "resolve anaphora (pronouns, 'that paper', 'they') and implicit "
            "topic. Keep named entities, dates, and filter terms intact.\n"
            "Output only the rewritten query - no commentary, no punctuation "
            "padding.\nIf the latest message is already self-contained, return "
            "it unchanged."
        )

        chat_messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]
        chat_messages.extend(
            {"role": m.get("role", "user"), "content": m.get("content", "")}
            for m in window
        )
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
            )
            rewritten = (response.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.warning("Multi-turn rewrite failed (%s); using latest turn", exc)
            return user_turns[-1]["content"]

        if not rewritten:
            return user_turns[-1]["content"]

        if self.cache_service and hasattr(self.cache_service, "set_query_analysis"):
            self.cache_service.set_query_analysis(
                cache_key_basis, {"rewrite": rewritten}, model_tag=model_tag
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

        page_size, offset = self._resolve_page_params(page, page_size)

        metadata_filters, semantic_query, use_semantic_ranking = self._analyze_query(
            user_query
        )

        filter_only = bool(metadata_filters and not use_semantic_ranking)
        embed_text = semantic_query.strip() or (user_query if not filter_only else "")
        query_embedding = (
            self._resolve_query_embedding(embed_text) if embed_text else None
        )
        if not query_embedding and not filter_only:
            return query_embedding_error_response(user_query, page, page_size)

        min_similarity = self._config.get_min_similarity_score()
        effective_score_threshold = self._effective_threshold(
            metadata_filters, min_similarity
        )

        search_results, filter_only_search = self._run_search(
            query_embedding=query_embedding,
            semantic_query=semantic_query,
            page_size=page_size,
            offset=offset,
            effective_score_threshold=effective_score_threshold,
            metadata_filters=metadata_filters,
            use_semantic_ranking=use_semantic_ranking,
        )

        if not search_results["documents"]:
            return query_no_results_response(user_query, page, page_size)

        context_docs, total_matching_docs, has_more_chunks, total_is_approximate = (
            self._assemble_context(
                search_results=search_results,
                filter_only_search=filter_only_search,
                metadata_filters=metadata_filters,
                offset=offset,
                page_size=page_size,
            )
        )

        if self._is_low_confidence(context_docs, search_results):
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
