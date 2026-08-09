from __future__ import annotations

from typing import Any, Dict, Literal

SearchStatus = Literal["ok", "zero_hits", "error"]

def status_for_hits(hit_count: int) -> SearchStatus:
    return "ok" if hit_count > 0 else "zero_hits"

def serialize_search_error(exc: Exception) -> Dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
    }
