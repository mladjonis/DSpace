import logging
from __future__ import annotations
from typing import Optional
from services.cache_service import CacheService
from services.chunking_service import ChunkingService
from services.container import ServiceContainer
from services.openai_service import OpenAIService
from services.query_analysis_service import QueryAnalysisService
from services.solr_service import SolrService
from services.vector_db_service import VectorDBService

logger = logging.getLogger(__name__)


class RagComponent:
    def __init__(self, container: ServiceContainer) -> None:
        self._container = container
        self._config = container.config
        self._fields = container.fields

        self.solr_service: SolrService = container.solr
        self.vector_db_service: VectorDBService = container.vector_db
        self.openai_service: OpenAIService = container.openai
        self.chunking_service: ChunkingService = container.chunker
        self.cache_service: CacheService = container.cache
        self.query_analysis_service: Optional[QueryAnalysisService] = (
            container.query_analysis
        )
        self.embedding_service = container.embeddings

        self.enable_metadata_filtering = (
            self._config.retrieval.enable_metadata_filtering
        )
        self.use_sentence_transformers = self._config.llm.use_sentence_transformers
        self.enable_hybrid_search = self._config.retrieval.enable_hybrid_search

        self.extraction_strategy = self._config.indexing.content_extraction_strategy
        self.extraction_field_list = list(self._fields.extraction_fields)
        logger.info("Using content extraction strategy: %s", self.extraction_strategy)
