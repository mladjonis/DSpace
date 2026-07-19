from __future__ import annotations
import logging
from flask import Blueprint, current_app, jsonify, request
from api.schemas import (
    ChatRequest,
    HealthResponse,
    IndexByIdRequest,
    IndexDeltaRequest,
    IndexRequest,
)
from api.validation import parse_request
from services.rag_service import RAGService

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _get_rag_service() -> RAGService:
    service = current_app.extensions.get("rag_service")
    if service is None:
        raise RuntimeError("rag_service not initialized; use create_app()")
    return service


@api_bp.route("/health", methods=["GET"])
def health_check():
    return jsonify(HealthResponse().model_dump()), 200


@api_bp.route("/chat", methods=["POST"])
def chat():
    body = parse_request(ChatRequest, request.get_json(silent=True) or {})

    service = _get_rag_service()
    result = service.query(
        body.effective_query,
        page=body.page,
        page_size=body.page_size,
        messages=[m.model_dump() for m in body.messages],
    )

    return jsonify(
        result.model_dump(exclude={"documents": {"__all__": {"chunks"}}})
    ), 200


@api_bp.route("/index", methods=["POST"])
def index_documents():
    body = parse_request(IndexRequest, request.get_json(silent=True) or {})

    service = _get_rag_service()
    result = service.index_all_documents(
        max_docs=body.max_docs,
        batch_size=body.batch_size if body.batch_size is not None else 100,
        clear_first=body.clear_first,
    )
    return jsonify(result.model_dump()), 200


@api_bp.route("/index-by-id", methods=["POST"])
def index_by_resource_ids():
    body = parse_request(IndexByIdRequest, request.get_json(silent=True) or {})

    service = _get_rag_service()
    result = service.index_by_resource_ids(body.resource_ids)
    return jsonify(result.model_dump()), 200


@api_bp.route("/index-delta", methods=["POST"])
def index_delta():
    body = parse_request(IndexDeltaRequest, request.get_json(silent=True) or {})

    service = _get_rag_service()
    result = service.index_delta(
        since=body.since,
        batch_size=body.batch_size if body.batch_size is not None else 100,
    )
    return jsonify(result.model_dump()), 200


@api_bp.route("/stats", methods=["GET"])
def get_stats():
    service = _get_rag_service()
    return jsonify(service.get_stats().model_dump()), 200


@api_bp.route("/reset", methods=["POST"])
def reset_index():
    service = _get_rag_service()
    return jsonify(service.reset_index().model_dump()), 200


__all__ = ["api_bp"]
