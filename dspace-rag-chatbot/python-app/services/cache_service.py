import json
import hashlib
import redis
from typing import Optional, List
from config import Config

class CacheService:

    QUERY_ANALYSIS_PREFIX = "qa:"
    EMBEDDING_PREFIX = "emb:"
    
    def __init__(self):
        self.enabled = Config.ENABLE_CACHE
        self.client = None
        
        if not self.enabled:
            print("Cache disabled, check env and init file")
            return
        
        try:
            self.client = redis.Redis(
                host=Config.REDIS_HOST,
                port=Config.REDIS_PORT,
                db=Config.REDIS_DB,
                password=Config.REDIS_PASSWORD,
                decode_responses=False,
                socket_connect_timeout=3,
                socket_timeout=2,
                retry_on_timeout=True
            )
            self.client.ping()
            print(f"Connected to Redis")
        except Exception as e:
            print(f"Could not connect to Redis>: {e}")
            self.enabled = False
            self.client = None
    
    def _make_key(self, prefix: str, text: str) -> str:
        text_hash = hashlib.sha256(text.strip().lower().encode('utf-8')).hexdigest()
        return f"{prefix}{text_hash}"
    
    def get_query_analysis(self, query: str) -> Optional[dict]:
        if not self.enabled or not self.client:
            return None
        
        try:
            key = self._make_key(self.QUERY_ANALYSIS_PREFIX, query)
            data = self.client.get(key)
            if data:
                return json.loads(data.decode('utf-8'))
        except Exception as e:
            print(f"Cache read error (query_analysis): {e}")
        
        return None
    
    def set_query_analysis(self, query: str, result: dict) -> bool:
        if not self.enabled or not self.client:
            return False
        
        try:
            key = self._make_key(self.QUERY_ANALYSIS_PREFIX, query)
            data = json.dumps(result).encode('utf-8')
            self.client.setex(key, Config.CACHE_TTL_QUERY_ANALYSIS, data)
            return True
        except Exception as e:
            print(f"Cache write error (query_analysis): {e}")
            return False
    
    def get_embedding(self, text: str) -> Optional[List[float]]:
        if not self.enabled or not self.client:
            return None
        
        try:
            key = self._make_key(self.EMBEDDING_PREFIX, text)
            data = self.client.get(key)
            if data:
                return json.loads(data.decode('utf-8'))
        except Exception as e:
            print(f"Cache read error (embedding): {e}")
        
        return None
    
    def set_embedding(self, text: str, embedding: List[float]) -> bool:
        if not self.enabled or not self.client:
            return False
        
        try:
            key = self._make_key(self.EMBEDDING_PREFIX, text)
            data = json.dumps(embedding).encode('utf-8')
            self.client.setex(key, Config.CACHE_TTL_EMBEDDING, data)
            return True
        except Exception as e:
            print(f"Cache write error (embedding): {e}")
            return False
    