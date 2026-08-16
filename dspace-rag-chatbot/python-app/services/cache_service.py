from __future__ import annotations

import hashlib
import json
import logging
import math
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, TypeVar

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from config import AppConfig

logger = logging.getLogger(__name__)

T = TypeVar("T")


#TODO: needs thorough testing, for full chat utilization
class CacheService:
    QUERY_ANALYSIS_KIND = "query_analysis"
    CHAT_REWRITE_KIND = "chat_rewrite"
    EMBEDDING_KIND = "embedding"
    RAG_ANSWER_KIND = "rag_answer"
    INDEX_STATE_KIND = "index_state"
    _SCHEMA_VERSION = 1
    _METRIC_NAMES = ("hits", "misses", "writes", "errors")

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        storage = config.storage

        self.enabled = storage.enable_cache
        self.client: Optional[redis.Redis] = None
        self._connected = False
        self._last_error: Optional[str] = None
        self._ttl_query_analysis = storage.cache_ttl_query_analysis
        self._ttl_embedding = storage.cache_ttl_embedding
        self._ttl_chat_rewrite = storage.cache_ttl_chat_rewrite
        self._ttl_rag_answer = getattr(storage, "cache_ttl_rag_answer", 3600)
        self._last_indexed_key = storage.last_indexed_key
        self._host = storage.redis_host
        self._port = storage.redis_port
        self._redis_max_attempts = int(
            getattr(storage, "redis_max_attempts", 3)
        )
        self._namespace = (
            str(getattr(storage, "cache_namespace", "dspace-rag-namespace")).strip(":")
            or "dspace-rag-namespace"
        )
        self._metrics: Dict[str, Dict[str, int]] = {
            kind: {name: 0 for name in self._METRIC_NAMES}
            for kind in (
                self.QUERY_ANALYSIS_KIND,
                self.CHAT_REWRITE_KIND,
                self.EMBEDDING_KIND,
                self.RAG_ANSWER_KIND,
            )
        }

        if not self.enabled:
            logger.info("Cache disabled, check env (and/or settings.py) and init file")
            return

        try:
            self.client = redis.Redis(
                host=storage.redis_host,
                port=storage.redis_port,
                db=storage.redis_db,
                password=storage.redis_password,
                decode_responses=False,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
                retry=Retry(
                    NoBackoff(), retries=self._redis_max_attempts - 1
                ),
                retry_on_timeout=True,
            )
            self.client.ping()
            self._mark_connected()
            logger.info(
                "Connected to Redis at %s:%s", storage.redis_host, storage.redis_port
            )
        except Exception as exc:
            self._mark_error(exc)
            logger.warning(
                "Redis unavailable at startup (%s); cache re-init will be tried later",
                self._last_error,
            )

    def _record(self, kind: str, metric: str) -> None:
        metrics = self._metrics.setdefault(
            kind, {name: 0 for name in self._METRIC_NAMES}
        )
        metrics[metric] = metrics.get(metric, 0) + 1

    def _mark_connected(self) -> None:
        recovered = self.enabled and not self._connected and self._last_error is not None
        self._connected = True
        self._last_error = None
        if recovered:
            logger.info("Redis cache connection recovered")

    def _mark_error(self, exc: Exception) -> None:
        self._connected = False
        self._last_error = str(exc)

    def status(self) -> dict:
        if self.enabled and self.client is not None:
            try:
                self.client.ping()
                self._mark_connected()
            except Exception as exc:
                self._mark_error(exc)

        return {
            "enabled": bool(self.enabled),
            "connected": bool(self.enabled and self._connected),
            "host": self._host if self.enabled else None,
            "port": self._port if self.enabled else None,
            "namespace": self._namespace,
            "last_error": self._last_error,
            "metrics": deepcopy(self._metrics),
        }

    def get_last_indexed_at(self) -> Optional[str]:
        if not self.enabled or self.client is None:
            return None
        try:
            value = self.client.get(self._last_indexed_key)
            self._mark_connected()
            if value is None:
                return None
            return value.decode("utf-8") if isinstance(value, bytes) else str(value)
        except Exception as exc:
            self._mark_error(exc)
            logger.warning("Failed to read last_indexed_at: %s", self._last_error)
            return None

    def set_last_indexed_at(self, value: str) -> bool:
        if not self.enabled or self.client is None:
            return False
        try:
            self.client.set(self._last_indexed_key, value.encode("utf-8"))
            self._mark_connected()
            return True
        except Exception as exc:
            self._mark_error(exc)
            logger.warning("Failed to write last_indexed_at: %s", self._last_error)
            return False

    def _make_key(
        self, kind: str, cache_key_input: str, model_tag: Optional[str] = None
    ) -> str:
        cache_key_hash = hashlib.sha256(cache_key_input.encode("utf-8")).hexdigest()
        tag_hash = (
            hashlib.sha256(model_tag.encode("utf-8")).hexdigest()[:16]
            if model_tag
            else "default"
        )
        return f"{self._namespace}:{kind}:{tag_hash}:{cache_key_hash}"

    def _delete_invalid(self, key: str) -> None:
        if self.client is None:
            return
        try:
            self.client.delete(key)
            self._mark_connected()
        except Exception as exc:
            self._mark_error(exc)

    def _decode_payload(self, raw: Any, *, kind: str) -> Any:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if not isinstance(raw, str):
            raise ValueError("cached value is not UTF-8 JSON")
        envelope = json.loads(raw)
        if not isinstance(envelope, dict):
            raise ValueError("cached envelope is not an object")
        if envelope.get("schema_version") != self._SCHEMA_VERSION:
            raise ValueError("cached envelope has an unsupported schema version")
        if envelope.get("kind") != kind:
            raise ValueError("cached envelope kind does not match its namespace")
        if "payload" not in envelope:
            raise ValueError("cached envelope has no payload")
        return envelope["payload"]

    def _get(
        self,
        kind: str,
        cache_key_input: str,
        *,
        model_tag: Optional[str],
        validator: Callable[[Any], Optional[T]],
    ) -> Optional[T]:
        if not self.enabled or self.client is None:
            return None

        key = self._make_key(kind, cache_key_input, model_tag=model_tag)
        try:
            raw = self.client.get(key)
            self._mark_connected()
        except Exception as exc:
            self._record(kind, "errors")
            self._mark_error(exc)
            logger.warning("Cache read error (%s): %s", kind, self._last_error)
            return None

        if raw is None:
            self._record(kind, "misses")
            return None

        try:
            payload = self._decode_payload(raw, kind=kind)
            validated = validator(payload)
            if validated is None:
                raise ValueError("cached payload failed validation")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            self._record(kind, "errors")
            self._record(kind, "misses")
            logger.warning("Invalid cache entry (%s): %s", kind, exc)
            self._delete_invalid(key)
            return None

        self._record(kind, "hits")
        return validated

    def _set(
        self,
        kind: str,
        cache_key_input: str,
        payload: Any,
        *,
        model_tag: Optional[str],
        ttl: int,
    ) -> bool:
        if not self.enabled or self.client is None:
            return False

        key = self._make_key(kind, cache_key_input, model_tag=model_tag)
        envelope = {
            "schema_version": self._SCHEMA_VERSION,
            "kind": kind,
            "payload": payload,
        }
        try:
            encoded = json.dumps(
                envelope,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            self.client.setex(key, ttl, encoded)
            self._mark_connected()
            self._record(kind, "writes")
            return True
        except Exception as exc:
            self._record(kind, "errors")
            self._mark_error(exc)
            logger.warning("Cache write error (%s): %s", kind, self._last_error)
            return False

    def _validate_query_analysis(self, value: Any) -> Optional[dict]:
        return deepcopy(value) if isinstance(value, dict) else None

    def _validate_chat_rewrite(self, value: Any) -> Optional[str]:
        if isinstance(value, str) and value.strip():
            return value
        return None

    def _validate_embedding(
        self,
        value: Any, expected_dimension: Optional[int]
    ) -> Optional[List[float]]:
        if not isinstance(value, list) or not value:
            return None
        if expected_dimension is not None and len(value) != expected_dimension:
            return None

        embedding: List[float] = []
        for component in value:
            if isinstance(component, bool) or not isinstance(component, (int, float)):
                return None
            numeric = float(component)
            if not math.isfinite(numeric):
                return None
            embedding.append(numeric)
        return embedding

    def _validate_rag_answer(self, value: Any) -> Optional[dict]:
        if not isinstance(value, dict):
            return None
        answer = value.get("answer")
        citations = value.get("citations")
        if not isinstance(answer, str) or not answer.strip():
            return None
        if not isinstance(citations, list):
            return None
        return {"answer": answer, "citations": deepcopy(citations)}

    def get_query_analysis(
        self, query: str, model_tag: Optional[str] = None
    ) -> Optional[dict]:
        return self._get(
            self.QUERY_ANALYSIS_KIND,
            query,
            model_tag=model_tag,
            validator=self._validate_query_analysis,
        )

    def set_query_analysis(
        self, query: str, result: dict, model_tag: Optional[str] = None
    ) -> bool:
        if not isinstance(result, dict):
            return False
        return self._set(
            self.QUERY_ANALYSIS_KIND,
            query,
            deepcopy(result),
            model_tag=model_tag,
            ttl=self._ttl_query_analysis,
        )

    def get_chat_rewrite(
        self, conversation: str, model_tag: Optional[str] = None
    ) -> Optional[str]:
        return self._get(
            self.CHAT_REWRITE_KIND,
            conversation,
            model_tag=model_tag,
            validator=self._validate_chat_rewrite,
        )

    def set_chat_rewrite(
        self, conversation: str, rewrite: str, model_tag: Optional[str] = None
    ) -> bool:
        if self._validate_chat_rewrite(rewrite) is None:
            return False
        return self._set(
            self.CHAT_REWRITE_KIND,
            conversation,
            rewrite,
            model_tag=model_tag,
            ttl=self._ttl_chat_rewrite,
        )

    def get_embedding(
        self,
        text: str,
        model_tag: Optional[str] = None,
        expected_dimension: Optional[int] = None,
    ) -> Optional[List[float]]:
        return self._get(
            self.EMBEDDING_KIND,
            text,
            model_tag=model_tag,
            validator=lambda value: self._validate_embedding(
                value, expected_dimension
            ),
        )

    def set_embedding(
        self, text: str, embedding: List[float], model_tag: Optional[str] = None
    ) -> bool:
        validated = self._validate_embedding(embedding, expected_dimension=None)
        if validated is None:
            return False
        return self._set(
            self.EMBEDDING_KIND,
            text,
            validated,
            model_tag=model_tag,
            ttl=self._ttl_embedding,
        )

    def get_rag_answer(
        self, request_hash: str, model_tag: Optional[str] = None
    ) -> Optional[dict]:
        return self._get(
            self.RAG_ANSWER_KIND,
            request_hash,
            model_tag=model_tag,
            validator=self._validate_rag_answer,
        )

    def set_rag_answer(
        self,
        request_hash: str,
        result: dict,
        model_tag: Optional[str] = None,
    ) -> bool:
        validated = self._validate_rag_answer(result)
        if validated is None:
            return False
        return self._set(
            self.RAG_ANSWER_KIND,
            request_hash,
            validated,
            model_tag=model_tag,
            ttl=self._ttl_rag_answer,
        )
