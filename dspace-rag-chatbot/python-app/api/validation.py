from __future__ import annotations

from typing import Any, Dict, List, Tuple, Type, TypeVar

from pydantic import BaseModel, ValidationError as PydanticValidationError

from utils.exceptions import ValidationError

T = TypeVar("T", bound=BaseModel)


def _field_path(loc: tuple) -> str | None:
    if not loc:
        return None
    return ".".join(str(part) for part in loc)


def _detail_from_pydantic_error(err: dict) -> dict:
    loc = err.get("loc", ())
    return {
        "field": _field_path(loc),
        "message": err["msg"],
        "type": err.get("type"),
    }


def _summary_message(details: List[dict]) -> str:
    if len(details) == 1:
        field = details[0]["field"] or "request"
        return f"{field}: {details[0]['message']}"
    if len(details) > 1:
        return f"Validation failed ({len(details)} errors)"
    return "Validation failed"


def format_validation_errors(
    exc: PydanticValidationError,
) -> Tuple[str, List[dict]]:
    details = [_detail_from_pydantic_error(err) for err in exc.errors()]
    return _summary_message(details), details


def parse_request(model_cls: Type[T], payload: Dict[str, Any]) -> T:
    try:
        return model_cls.model_validate(payload or {})
    except PydanticValidationError as exc:
        summary, details = format_validation_errors(exc)
        raise ValidationError(summary, details=details) from exc
