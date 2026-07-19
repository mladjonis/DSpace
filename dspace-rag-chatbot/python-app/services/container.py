from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional
from config import (AppConfig, FieldsConfig, get_config, get_fields_config)
from services.cache_service import CacheService
from services.chunking_service import ChunkingService
from services.openai_service import OpenAIService
from services.query_analysis_service import QueryAnalysisService
from services.solr_service import SolrService
from services.vector_db_service import VectorDBService

logger = logging.getLogger(__name__)

@dataclass
class ServiceContainer:
    config: AppConfig
    fields: FieldsConfig
    cache: CacheService
    solr: SolrService
    vector_db: VectorDBService
    openai: OpenAIService
    chunker: ChunkingService
    embeddings: object  # OpenAIService or SentenceTransformerService
    query_analysis: Optional[QueryAnalysisService]

    @classmethod
    def build(
        cls,
        config: Optional[AppConfig] = None,
        fields: Optional[FieldsConfig] = None,
    ) -> "ServiceContainer":
        config = config or get_config()
        fields = fields or get_fields_config()

        cache = CacheService(config=config)
        solr = SolrService(config=config, fields=fields)
        vector_db = VectorDBService(config=config, fields=fields)
        openai = OpenAIService(config=config)
        chunker = ChunkingService(config=config, fields=fields)

        if config.llm.use_sentence_transformers:
            try:
                from services.sentence_transformer_service import (
                    SentenceTransformerService,
                )

                embeddings = SentenceTransformerService(config=config)
                logger.info(
                    "Embedding backend: SentenceTransformer (%s)",
                    config.llm.sentence_transformer_model,
                )
            except ImportError as exc:
                logger.warning(
                    "Sentence Transformers unavailable (%s); falling back to OpenAI embeddings",
                    exc,
                )
                embeddings = openai
        else:
            embeddings = openai
            logger.info(
                "Embedding backend: OpenAI (%s)", config.llm.openai_embedding_model
            )

        if config.retrieval.enable_metadata_filtering:
            query_analysis: Optional[QueryAnalysisService] = QueryAnalysisService(
                config=config,
                fields=fields,
                openai_service=openai,
                cache_service=cache,
            )
            logger.info("Metadata filtering: enabled (query analysis initialised)")
        else:
            query_analysis = None
            logger.info("Metadata filtering: disabled")

        return cls(
            config=config,
            fields=fields,
            cache=cache,
            solr=solr,
            vector_db=vector_db,
            openai=openai,
            chunker=chunker,
            embeddings=embeddings,
            query_analysis=query_analysis,
        )
