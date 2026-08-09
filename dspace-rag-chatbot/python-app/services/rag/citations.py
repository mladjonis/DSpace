from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def filter_verified_citations(
    citations: Any,
    context_documents: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    if not isinstance(citations, list):
        logger.warning(
            "Filtered generated citations because the citation payload is not a list"
        )
        return []

    verified: List[Dict[str, Any]] = []
    for position, citation in enumerate(citations):
        reason = None
        document_index = None

        if not isinstance(citation, Mapping):
            reason = "citation is not an object"
        else:
            document_index = citation.get("document_index")
            quote = citation.get("quote")

            if type(document_index) is not int:
                reason = "document_index is missing or is not an integer"
            elif not 1 <= document_index <= len(context_documents):
                reason = "document_index is outside the returned document range"
            elif not isinstance(quote, str) or not quote.strip():
                reason = "quote is missing, empty, or is not a string"
            else:
                document = context_documents[document_index - 1]
                content = (
                    document.get("content")
                    if isinstance(document, Mapping)
                    else None
                )
                if not isinstance(content, str):
                    reason = "returned document content is not a string"
                elif quote not in content:
                    reason = "quote does not occur literally in returned document"
                else:
                    verified.append(
                        {
                            "document_index": document_index,
                            "quote": quote,
                            "verified": True,
                        }
                    )

        if reason is not None:
            logger.warning(
                "Filtered generated citation at position %d "
                "(document_index=%r): %s",
                position,
                document_index,
                reason,
            )

    return verified
