from __future__ import annotations
import logging
from dotenv import load_dotenv

load_dotenv()

from config.fields import (
    FieldsConfig,
    FieldsConfigError,
    get_fields_config,
    load_fields_config,
    reset_fields_cache,
)
from config.settings import (
    AppConfig,
    FlaskConfig,
    IndexingConfig,
    LLMConfig,
    RetrievalConfig,
    StorageConfig,
    get_config,
    reset_config_cache,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AppConfig",
    "FieldsConfig",
    "FieldsConfigError",
    "FlaskConfig",
    "IndexingConfig",
    "LLMConfig",
    "RetrievalConfig",
    "StorageConfig",
    "get_config",
    "get_fields_config",
    "load_fields_config",
    "reset_config_cache",
    "reset_fields_cache",
]
