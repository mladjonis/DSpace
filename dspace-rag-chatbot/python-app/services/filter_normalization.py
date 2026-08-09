from __future__ import annotations

from calendar import monthrange
from copy import deepcopy
import re
from typing import Any, Dict, Mapping


DATE_FILTER_FIELDS = frozenset({"dc.date.issued_dt"})
_YEAR = re.compile(r"^\d{4}$")
_CALENDAR_MONTH = re.compile(r"^(\d{4})-(\d{2})$")
_CALENDAR_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _date_boundary(value: Any, *, upper: bool) -> Any:
    if isinstance(value, bool):
        return deepcopy(value)

    text = str(value).strip()
    if _YEAR.fullmatch(text):
        if upper:
            return f"{text}-12-31T23:59:59.999999Z"
        return f"{text}-01-01T00:00:00Z"
    month = _CALENDAR_MONTH.fullmatch(text)
    if month:
        try:
            last_day = monthrange(int(month.group(1)), int(month.group(2)))[1]
        except ValueError:
            return deepcopy(value)
        if upper:
            return f"{text}-{last_day:02d}T23:59:59.999999Z"
        return f"{text}-01T00:00:00Z"
    if _CALENDAR_DAY.fullmatch(text):
        if upper:
            return f"{text}T23:59:59.999999Z"
        return f"{text}T00:00:00Z"
    return deepcopy(value)


def _normalise_range(value: Mapping[str, Any]) -> Dict[str, Any]:
    result = deepcopy(dict(value))
    if result.get("from") not in (None, ""):
        result["from"] = _date_boundary(result["from"], upper=False)
    if result.get("to") not in (None, ""):
        result["to"] = _date_boundary(result["to"], upper=True)
    return result


def _normalise_date_value(value: Any) -> Any:
    if isinstance(value, Mapping) and ("from" in value or "to" in value):
        return _normalise_range(value)

    if isinstance(value, list):
        normalised = []
        for item in value:
            if isinstance(item, Mapping) and ("from" in item or "to" in item):
                normalised.append(_normalise_range(item))
                continue

            lower = _date_boundary(item, upper=False)
            upper = _date_boundary(item, upper=True)
            if lower != item or upper != item:
                normalised.append({"from": lower, "to": upper})
            else:
                normalised.append(deepcopy(item))
        return normalised

    lower = _date_boundary(value, upper=False)
    upper = _date_boundary(value, upper=True)
    if lower != value or upper != value:
        return {"from": lower, "to": upper}
    return deepcopy(value)


def normalize_metadata_filters(
    metadata_filters: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    if not metadata_filters:
        return {}

    normalized: Dict[str, Any] = {}
    for field, value in metadata_filters.items():
        if field in DATE_FILTER_FIELDS:
            normalized[field] = _normalise_date_value(value)
        else:
            normalized[field] = deepcopy(value)
    return normalized
