import json
import hashlib
import logging
from typing import List, Optional
import redis
from config import AppConfig

logger = logging.getLogger(__name__)


class CacheService:
    QUERY_ANALYSIS_PREFIX = "qa:"
    EMBEDDING_PREFIX = "emb:"

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        storage = config.storage

        self.enabled = storage.enable_cache
        self.client: Optional[redis.Redis] = None
        self._ttl_query_analysis = storage.cache_ttl_query_analysis
        self._ttl_embedding = storage.cache_ttl_embedding
        self._last_indexed_key = storage.last_indexed_key
        self._host = storage.redis_host
        self._port = storage.redis_port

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
                socket_connect_timeout=3,
                socket_timeout=2,
                retry_on_timeout=True,
            )
            self.client.ping()
            logger.info(
                "Connected to Redis at %s:%s", storage.redis_host, storage.redis_port
            )
        except redis.RedisError as e:
            logger.warning("Could not connect to Redis: %s", e)
            self.enabled = False
            self.client = None
        except Exception as e:
            logger.warning("Unexpected error initializing Redis: %s", e, exc_info=True)
            self.enabled = False
            self.client = None

    def status(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "connected": bool(self.enabled and self.client is not None),
            "host": self._host if self.enabled else None,
            "port": self._port if self.enabled else None,
        }

    def get_last_indexed_at(self) -> Optional[str]:
        if not self.enabled or not self.client:
            return None
        try:
            value = self.client.get(self._last_indexed_key)
            if value is None:
                return None
            return value.decode("utf-8") if isinstance(value, bytes) else str(value)
        except redis.RedisError as e:
            logger.warning("Failed to read last_indexed_at: %s", e)
            return None

    def set_last_indexed_at(self, value: str) -> bool:
        if not self.enabled or not self.client:
            return False
        try:
            self.client.set(self._last_indexed_key, value.encode("utf-8"))
            return True
        except redis.RedisError as e:
            logger.warning("Failed to write last_indexed_at: %s", e)
            return False

    def _make_key(
        self, prefix: str, text: str, model_tag: Optional[str] = None
    ) -> str:
        text_hash = hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()
        if model_tag:
            return f"{prefix}{model_tag}:{text_hash}"
        return f"{prefix}{text_hash}"

    def get_query_analysis(
        self, query: str, model_tag: Optional[str] = None
    ) -> Optional[dict]:
        if not self.enabled or not self.client:
            return None

        try:
            key = self._make_key(self.QUERY_ANALYSIS_PREFIX, query, model_tag=model_tag)
            data = self.client.get(key)
            if data:
                return json.loads(data.decode("utf-8"))
        except (redis.RedisError, json.JSONDecodeError) as e:
            logger.warning("Cache read error (query_analysis): %s", e)

        return None

    def set_query_analysis(
        self, query: str, result: dict, model_tag: Optional[str] = None
    ) -> bool:
        if not self.enabled or not self.client:
            return False

        try:
            key = self._make_key(self.QUERY_ANALYSIS_PREFIX, query, model_tag=model_tag)
            data = json.dumps(result).encode("utf-8")
            #TODO: check if this is the correct TTL
            self.client.setex(key, self._ttl_query_analysis, data)
            return True
        except (redis.RedisError, TypeError, ValueError) as e:
            logger.warning("Cache write error (query_analysis): %s", e)
            return False

    def get_embedding(
        self, text: str, model_tag: Optional[str] = None
    ) -> Optional[List[float]]:
        if not self.enabled or not self.client:
            return None

        try:
            key = self._make_key(self.EMBEDDING_PREFIX, text, model_tag=model_tag)
            data = self.client.get(key)
            if data:
                return json.loads(data.decode("utf-8"))
        except (redis.RedisError, json.JSONDecodeError) as e:
            logger.warning("Cache read error (embedding): %s", e)

        return None

    def set_embedding(
        self, text: str, embedding: List[float], model_tag: Optional[str] = None
    ) -> bool:
        if not self.enabled or not self.client:
            return False

        try:
            key = self._make_key(self.EMBEDDING_PREFIX, text, model_tag=model_tag)
            data = json.dumps(embedding).encode("utf-8")
            self.client.setex(key, self._ttl_embedding, data)
            return True
        except (redis.RedisError, TypeError, ValueError) as e:
            logger.warning("Cache write error (embedding): %s", e)
            return False
