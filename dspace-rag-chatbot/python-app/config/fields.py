from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_REQUIRED_KEYS = (
    "extraction_fields",
    "metadata_fields",
    "query_analysis_filter_fields",
    "exact_metadata_match_fields",
    "semantic_mapping",
    "field_descriptions",
    "filterable_list_fields",
    "case_insensitive_text_fields",
    "text_index_fields",
)


class FieldsConfigError(Exception):
    """Raised when fields.yaml is missing, invalid, or incomplete."""


@dataclass(frozen=True)
class FieldsConfig:
    extraction_fields: List[str] = field(default_factory=list)
    metadata_fields: List[str] = field(default_factory=list)
    query_analysis_filter_fields: List[str] = field(default_factory=list)
    exact_metadata_match_fields: List[str] = field(default_factory=list)
    semantic_mapping: Dict[str, str] = field(default_factory=dict)
    field_descriptions: Dict[str, str] = field(default_factory=dict)
    filterable_list_fields: List[str] = field(default_factory=list)
    case_insensitive_text_fields: List[str] = field(default_factory=list)
    text_index_fields: List[str] = field(default_factory=list)


def _require_str_list(
    data: dict[str, Any], key: str, path: Path
) -> List[str]:
    value = data.get(key)
    if value is None:
        raise FieldsConfigError(f"{path}: missing required key '{key}'")
    if not isinstance(value, list) or not value:
        raise FieldsConfigError(
            f"{path}: '{key}' must be a non-empty list of strings"
        )
    for i, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise FieldsConfigError(
                f"{path}: '{key}[{i}]' must be a non-empty string"
            )
    return list(value)


def _require_str_dict(
    data: dict[str, Any], key: str, path: Path
) -> Dict[str, str]:
    value = data.get(key)
    if value is None:
        raise FieldsConfigError(f"{path}: missing required key '{key}'")
    if not isinstance(value, dict) or not value:
        raise FieldsConfigError(
            f"{path}: '{key}' must be a non-empty mapping of strings"
        )
    result: Dict[str, str] = {}
    for k, v in value.items():
        if not isinstance(k, str) or not k.strip():
            raise FieldsConfigError(
                f"{path}: '{key}' keys must be non-empty strings"
            )
        if not isinstance(v, str) or not v.strip():
            raise FieldsConfigError(
                f"{path}: '{key}[{k!r}]' must be a non-empty string"
            )
        result[k] = v
    return result


def _parse_fields_data(data: Any, path: Path) -> FieldsConfig:
    if not isinstance(data, dict):
        raise FieldsConfigError(
            f"{path}: root must be a mapping, got {type(data).__name__}"
        )
    missing = [k for k in _REQUIRED_KEYS if k not in data]
    if missing:
        raise FieldsConfigError(
            f"{path}: missing required keys: {', '.join(missing)}"
        )
    metadata_fields = _require_str_list(data, "metadata_fields", path)
    query_analysis_filter_fields = _require_str_list(
        data,
        "query_analysis_filter_fields",
        path,
    )
    unknown_filter_fields = [
        name
        for name in query_analysis_filter_fields
        if name not in metadata_fields
    ]
    if unknown_filter_fields:
        raise FieldsConfigError(
            f"{path}: 'query_analysis_filter_fields' contains fields not "
            f"present in 'metadata_fields': {', '.join(unknown_filter_fields)}"
        )

    return FieldsConfig(
        extraction_fields=_require_str_list(data, "extraction_fields", path),
        metadata_fields=metadata_fields,
        query_analysis_filter_fields=query_analysis_filter_fields,
        exact_metadata_match_fields=_require_str_list(
            data, "exact_metadata_match_fields", path
        ),
        semantic_mapping=_require_str_dict(data, "semantic_mapping", path),
        field_descriptions=_require_str_dict(data, "field_descriptions", path),
        filterable_list_fields=_require_str_list(
            data, "filterable_list_fields", path
        ),
        case_insensitive_text_fields=_require_str_list(
            data, "case_insensitive_text_fields", path
        ),
        text_index_fields=_require_str_list(data, "text_index_fields", path),
    )


def load_fields_config(path: Optional[Path] = None) -> FieldsConfig:
    if path is None:
        path = Path(__file__).resolve().parent / "fields.yaml"
    path = Path(path)

    if not path.is_file():
        raise FieldsConfigError(f"fields config not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise FieldsConfigError(
            f"failed to parse YAML at {path}: {exc}"
        ) from exc
    except OSError as exc:
        raise FieldsConfigError(
            f"failed to read fields config at {path}: {exc}"
        ) from exc

    if raw is None:
        raise FieldsConfigError(f"{path}: file is empty")

    return _parse_fields_data(raw, path)


_fields_singleton: Optional[FieldsConfig] = None


def get_fields_config() -> FieldsConfig:
    global _fields_singleton
    if _fields_singleton is None:
        _fields_singleton = load_fields_config()
    return _fields_singleton


def reset_fields_cache() -> None:
    global _fields_singleton
    _fields_singleton = None
