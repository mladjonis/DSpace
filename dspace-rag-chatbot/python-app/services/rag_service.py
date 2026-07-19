import logging
from typing import Dict, List, Optional, Union
from api.schemas import ChatResponse, IndexReport, ResetResponse, StatsResponse
from services.container import ServiceContainer
from services.rag.base import RagComponent
from services.rag.indexing import DocumentIndexer
from services.rag.query_pipeline import QueryPipeline
from services.rag.responses import reset_response, stats_response

logger = logging.getLogger(__name__)


class RAGService(RagComponent):
    def __init__(self, container: ServiceContainer) -> None:
        super().__init__(container)
        self._indexer = DocumentIndexer(container)
        self._query_pipeline = QueryPipeline(container)

    def query(
        self,
        user_query: str,
        page: int = 1,
        page_size: Optional[int] = None,
        messages: Optional[List[Dict[str, str]]] = None,
    ) -> ChatResponse:
        return self._query_pipeline.query(
            user_query, page=page, page_size=page_size, messages=messages
        )

    def index_all_documents(
        self,
        max_docs: Optional[int] = None,
        batch_size: int = 100,
        clear_first: bool = False,
    ) -> IndexReport:
        return self._indexer.index_all_documents(
            max_docs=max_docs, batch_size=batch_size, clear_first=clear_first
        )

    def index_by_resource_ids(
        self, resource_ids: Union[str, List[str]]
    ) -> IndexReport:
        return self._indexer.index_by_resource_ids(resource_ids)

    def index_delta(
        self,
        since: Optional[str] = None,
        batch_size: int = 100,
    ) -> IndexReport:
        return self._indexer.index_delta(since=since, batch_size=batch_size)

    def get_stats(self) -> StatsResponse:
        vector_db = self.vector_db_service.status()

        if hasattr(self.embedding_service, "embedding_info"):
            embedding = self.embedding_service.embedding_info()
        else:
            embedding = {
                "source": "openai",
                "model": self._config.llm.openai_embedding_model,
                "dimension": None,
            }

        cache = (
            self.cache_service.status()
            if hasattr(self.cache_service, "status")
            else {"enabled": False, "connected": False}
        )

        solr_collection = self._config.storage.solr_collection
        try:
            solr_info = {
                "collection": solr_collection,
                "field_count": len(self.solr_service.get_all_field_names()),
            }
        except Exception as e:
            logger.warning("Could not introspect Solr fields: %s", e)
            solr_info = {"collection": solr_collection, "field_count": None}

        last_indexed_at = None
        if hasattr(self.cache_service, "get_last_indexed_at"):
            last_indexed_at = self.cache_service.get_last_indexed_at()

        return stats_response(
            vector_db=vector_db,
            embedding=embedding,
            cache=cache,
            solr=solr_info,
            last_indexed_at=last_indexed_at,
        )

    def reset_index(self) -> ResetResponse:
        success = self.vector_db_service.clear_collection()

        return reset_response(
            success=success,
            message=(
                "Vector database cleared"
                if success
                else "Failed to clear vector database"
            ),
        )
