from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional
from api.schemas import (
    CacheInfo,
    ChatResponse,
    EmbeddingInfo,
    IndexReport,
    Pagination,
    ResetResponse,
    SolrInfo,
    StatsResponse,
    VectorDBStats,
)
from services.rag.citations import filter_verified_citations

logger = logging.getLogger(__name__)


def index_report(
    *,
    success: bool,
    message: str,
    indexed: int = 0,
    total_chunks: int = 0,
    failed: int = 0,
    failed_ids: Optional[List[str]] = None,
    total_in_db: Optional[int] = None,
    last_indexed_at: Optional[str] = None,
) -> IndexReport:
    return IndexReport(
        success=success,
        message=message,
        indexed=indexed,
        total_chunks=total_chunks,
        failed=failed,
        failed_ids=failed_ids or [],
        total_in_db=total_in_db,
        last_indexed_at=last_indexed_at,
    )


def pagination(
    *,
    page: int,
    page_size: int,
    total_results: int = 0,
    has_more: bool = False,
    total_results_is_approximate: bool = False,
) -> Pagination:
    return Pagination(
        page=page,
        page_size=page_size,
        total_results=total_results,
        has_more=has_more,
        total_results_is_approximate=total_results_is_approximate,
    )


def build_chat_response(
    *,
    user_query: str,
    page: int,
    page_size: int,
    response: str,
    success: bool = True,
    documents: Optional[List[Dict[str, Any]]] = None,
    no_answer: bool = False,
    num_docs_found: Optional[int] = None,
    citations: Optional[List[Dict[str, Any]]] = None,
    error: Optional[str] = None,
    total_results: int = 0,
    has_more: bool = False,
    total_results_is_approximate: bool = False,
) -> ChatResponse:
    total_results = max(0, int(total_results))
    num_docs_found = total_results
    return ChatResponse(
        success=success,
        response=response,
        query=user_query,
        documents=documents or [],
        no_answer=no_answer,
        num_docs_found=num_docs_found,
        citations=citations or [],
        error=error,
        pagination=pagination(
            page=page,
            page_size=page_size,
            total_results=total_results,
            has_more=has_more,
            total_results_is_approximate=total_results_is_approximate,
        ),
    )


def stats_response(
    *,
    vector_db: Dict[str, Any],
    embedding: Dict[str, Any],
    cache: Dict[str, Any],
    solr: Dict[str, Any],
    last_indexed_at: Optional[str] = None,
) -> StatsResponse:
    return StatsResponse(
        vector_db=VectorDBStats.model_validate(vector_db),
        embedding=EmbeddingInfo.model_validate(embedding),
        cache=CacheInfo.model_validate(cache),
        solr=SolrInfo.model_validate(solr),
        last_indexed_at=last_indexed_at,
    )


def reset_response(*, success: bool, message: str) -> ResetResponse:
    return ResetResponse(success=success, message=message)


def query_embedding_error_response(
    user_query: str, page: int, page_size: int
) -> ChatResponse:
    return build_chat_response(
        user_query=user_query,
        page=page,
        page_size=page_size,
        success=False,
        response="Error creating query embedding",
        error="Embedding creation failed",
    )


def query_no_results_response(
    user_query: str,
    page: int,
    page_size: int,
    *,
    total_matching_docs: int = 0,
    total_is_approximate: bool = False,
) -> ChatResponse:
    response = (
        f"There are no more results on page {page}."
        if page > 1 and total_matching_docs > 0
        else (
            "I couldn't find any documents relevant to your query in the "
            "repository. Please try rephrasing your question or using "
            "different keywords."
        )
    )
    return build_chat_response(
        user_query=user_query,
        page=page,
        page_size=page_size,
        response=response,
        no_answer=True,
        total_results=total_matching_docs,
        total_results_is_approximate=total_is_approximate,
    )


def query_title_no_results_response(
    user_query: str,
    page: int,
    page_size: int,
) -> ChatResponse:
    return build_chat_response(
        user_query=user_query,
        page=page,
        page_size=page_size,
        response=(
            "I couldn't find a repository item with a title matching your "
            "request. You can rephrase the title or ask me to search for "
            "related works instead."
        ),
        no_answer=True,
        total_results=0,
        has_more=False,
    )


def query_low_confidence_response(
    *,
    user_query: str,
    page: int,
    page_size: int,
    context_docs: List[Dict[str, Any]],
    total_matching_docs: int,
    has_more_chunks: bool,
    total_is_approximate: bool,
) -> ChatResponse:
    terminal_page = page > 1
    logger.info(
        "Low-confidence retrieval for query %r; skipping LLM call",
        user_query[:80],
    )
    return build_chat_response(
        user_query=user_query,
        page=page,
        page_size=page_size,
        response=(
            "No more sufficiently relevant results."
            if terminal_page
            else (
                "I couldn't find documents in this repository that clearly "
                "answer your query. Try rephrasing or different keywords."
            )
        ),
        documents=[] if terminal_page else context_docs,
        no_answer=True,
        num_docs_found=total_matching_docs,
        total_results=total_matching_docs,
        has_more=False if terminal_page else has_more_chunks,
        total_results_is_approximate=total_is_approximate,
    )


def query_generation_error_response(
    *,
    user_query: str,
    page: int,
    page_size: int,
    context_docs: List[Dict[str, Any]],
    total_matching_docs: int,
    has_more_chunks: bool,
    total_is_approximate: bool,
) -> ChatResponse:
    return build_chat_response(
        user_query=user_query,
        page=page,
        page_size=page_size,
        success=False,
        response="Error generating response",
        documents=context_docs,
        num_docs_found=total_matching_docs,
        error="Response generation failed",
        total_results=total_matching_docs,
        has_more=has_more_chunks,
        total_results_is_approximate=total_is_approximate,
    )


def query_success_response(
    *,
    user_query: str,
    page: int,
    page_size: int,
    response: str,
    context_docs: List[Dict[str, Any]],
    total_matching_docs: int,
    citations: List[Dict[str, Any]],
    has_more_chunks: bool,
    total_is_approximate: bool,
) -> ChatResponse:
    return build_chat_response(
        user_query=user_query,
        page=page,
        page_size=page_size,
        response=response,
        documents=context_docs,
        num_docs_found=total_matching_docs,
        citations=filter_verified_citations(citations, context_docs),
        total_results=total_matching_docs,
        has_more=has_more_chunks,
        total_results_is_approximate=total_is_approximate,
    )
