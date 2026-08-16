from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


_DEFAULT_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
_DEFAULT_FIELDS_PATH = Path(__file__).resolve().parent / "fields.yaml"


def _settings_config(**overrides) -> SettingsConfigDict:
    return SettingsConfigDict(
        env_file=str(_DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        **overrides,
    )


class LLMConfig(BaseSettings):
    model_config = _settings_config()

    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o", alias="OPENAI_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL"
    )
    openai_query_analysis_model: str = Field(
        default="gpt-4o-mini", alias="OPENAI_QUERY_ANALYSIS_MODEL"
    )
    
    use_sentence_transformers: bool = Field(
        default=False, alias="USE_SENTENCE_TRANSFORMERS"
    )
    sentence_transformer_model: str = Field(
        default="all-MiniLM-L6-v2", alias="SENTENCE_TRANSFORMER_MODEL"
    )

    temperature: float = Field(default=0.3, alias="TEMPERATURE")
    max_context_tokens: int = Field(default=6000, alias="MAX_CONTEXT_TOKENS")

    structured_output: bool = Field(default=True, alias="LLM_STRUCTURED_OUTPUT")


class IndexingConfig(BaseSettings):
    model_config = _settings_config()

    enable_chunking: bool = Field(default=True, alias="ENABLE_CHUNKING")

    chunk_size_openai: int = Field(default=6000, alias="CHUNK_SIZE_OPENAI")
    chunk_size_sentence_transformers: int = Field(
        default=1500, alias="CHUNK_SIZE_SENTENCE_TRANSFORMERS"
    )
    chunk_overlap_percentage: float = Field(
        default=0.1, alias="CHUNK_OVERLAP_PERCENTAGE"
    )
    min_chunk_size: int = Field(default=50, alias="MIN_CHUNK_SIZE")

    # options: 'combined' or 'field_list'
    content_extraction_strategy: str = Field(
        default="field_list", alias="CONTENT_EXTRACTION_STRATEGY"
    )

    min_remaining_context_tokens: int = Field(
        default=100, alias="MIN_REMAINING_CONTEXT_TOKENS"
    )
    important_text_max_ratio: float = Field(
        default=0.3, alias="IMPORTANT_TEXT_MAX_RATIO"
    )


class RetrievalConfig(BaseSettings):
    model_config = _settings_config()

    default_page_size: int = Field(default=10, alias="DEFAULT_PAGE_SIZE")
    max_page_size: int = Field(default=50, alias="MAX_PAGE_SIZE")

    enable_metadata_filtering: bool = Field(
        default=True, alias="ENABLE_METADATA_FILTERING"
    )

    enable_hybrid_search: bool = Field(default=True, alias="ENABLE_HYBRID_SEARCH")
    hybrid_vector_results: int = Field(default=30, alias="HYBRID_VECTOR_RESULTS")
    hybrid_bm25_results: int = Field(default=30, alias="HYBRID_BM25_RESULTS")
    hybrid_result_window_pages: int = Field(
        default=3,
        alias="HYBRID_RESULT_WINDOW_PAGES",
        ge=1,
    )
    rrf_k: int = Field(default=20, alias="RRF_K")

    #TODO: check values and following settings (no_answer_threshold, hybrid_bm25_min_score_ratio, hybrid_parent_gap_cutoff_ratio), there are still some cases that are not quite correct.
    # possible refactor of hybrid search and use ranking by each path (arm) of the pipeline and then group
    hybrid_bm25_min_score_ratio: float = Field(
        default=0.25, alias="HYBRID_BM25_MIN_SCORE_RATIO"
    )
    hybrid_parent_gap_cutoff_ratio: float = Field(
        default=0.5, alias="HYBRID_PARENT_GAP_CUTOFF_RATIO"
    )
    solr_bm25_query_fields: str = Field(
        default="dc.title^3 dc.description.abstract^2 fulltext dc.subject^2 author^2",
        alias="SOLR_BM25_QUERY_FIELDS",
    )

    # options: 'max_score', 'mean_top_k', 'sum_top_k'.
    parent_aggregation_strategy: str = Field(
        default="mean_top_k", alias="PARENT_AGGREGATION_STRATEGY"
    )
    parent_aggregation_top_k: int = Field(
        default=3, alias="PARENT_AGGREGATION_TOP_K"
    )

    bm25_only_parent_cap: int = Field(default=5, alias="BM25_ONLY_PARENT_CAP")

    bm25_chunks_per_parent: int = Field(default=2, alias="BM25_CHUNKS_PER_PARENT")

    min_similarity_score_openai: float = Field(
        default=0.35, alias="MIN_SIMILARITY_SCORE_OPENAI"
    )
    min_similarity_score_sentence_transformers: float = Field(
        default=0.25, alias="MIN_SIMILARITY_SCORE_SENTENCE_TRANSFORMERS"
    )

    filter_threshold_factor: float = Field(
        default=0.5, alias="FILTER_THRESHOLD_FACTOR"
    )
    use_gap_based_cutoff: bool = Field(default=False, alias="USE_GAP_BASED_CUTOFF")
    gap_based_cutoff_ratio: float = Field(
        default=0.75, alias="GAP_BASED_CUTOFF_RATIO"
    )

    neighbor_chunks_before: int = Field(default=1, alias="NEIGHBOR_CHUNKS_BEFORE")
    neighbor_chunks_after: int = Field(default=1, alias="NEIGHBOR_CHUNKS_AFTER")

    # when false, only matched chunks + their neighbors are returned
    # when true, the full parent document is aggregated
    retrieve_full_document_window: bool = Field(
        default=False, alias="RETRIEVE_FULL_DOCUMENT_WINDOW"
    )

    no_answer_threshold: float = Field(default=0.25, alias="NO_ANSWER_THRESHOLD")

    no_answer_dense_min_score: Optional[float] = Field(
        default=None, alias="NO_ANSWER_DENSE_MIN_SCORE", ge=-1.0, le=1.0
    )
    no_answer_dense_min_margin: float = Field(
        default=0.0, alias="NO_ANSWER_DENSE_MIN_MARGIN", ge=0.0
    )
    no_answer_lexical_min_score: float = Field(
        default=7.5, alias="NO_ANSWER_LEXICAL_MIN_SCORE", ge=0.0
    )
    no_answer_lexical_min_query_coverage: float = Field(
        default=0.50,
        alias="NO_ANSWER_LEXICAL_MIN_QUERY_COVERAGE",
        ge=0.0,
        le=1.0,
    )
    no_answer_lexical_min_margin_ratio: float = Field(
        default=0.0,
        alias="NO_ANSWER_LEXICAL_MIN_MARGIN_RATIO",
        ge=0.0,
        le=1.0,
    )
    no_answer_dual_arm_dense_floor: float = Field(
        default=0.40,
        alias="NO_ANSWER_DUAL_ARM_DENSE_FLOOR",
        ge=-1.0,
        le=1.0,
    )
    no_answer_dual_arm_lexical_floor: float = Field(
        default=2.0, alias="NO_ANSWER_DUAL_ARM_LEXICAL_FLOOR", ge=0.0
    )
    no_answer_dual_arm_min_query_coverage: float = Field(
        default=0.40,
        alias="NO_ANSWER_DUAL_ARM_MIN_QUERY_COVERAGE",
        ge=0.0,
        le=1.0,
    )
    no_answer_filtered_dense_min_score: float = Field(
        default=0.30,
        alias="NO_ANSWER_FILTERED_DENSE_MIN_SCORE",
        ge=-1.0,
        le=1.0,
    )
    no_answer_filtered_dense_min_query_coverage: float = Field(
        default=0.25,
        alias="NO_ANSWER_FILTERED_DENSE_MIN_QUERY_COVERAGE",
        ge=0.0,
        le=1.0,
    )
    no_answer_min_credible_hits: int = Field(
        default=1, alias="NO_ANSWER_MIN_CREDIBLE_HITS", ge=1
    )

    chunks_scroll_page_size: int = Field(
        default=256, alias="CHUNKS_SCROLL_PAGE_SIZE"
    )

    def get_min_similarity_score(self, use_sentence_transformers: bool) -> float:
        if use_sentence_transformers:
            return self.min_similarity_score_sentence_transformers
        return self.min_similarity_score_openai


class StorageConfig(BaseSettings):
    model_config = _settings_config()

    qdrant_host: str = Field(default="localhost", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, alias="QDRANT_PORT")
    qdrant_collection: str = Field(
        default="dspace_documents", alias="QDRANT_COLLECTION"
    )
    qdrant_path: str = Field(default="./qdrant_storage", alias="QDRANT_PATH")
    qdrant_in_memory: bool = Field(default=False, alias="QDRANT_IN_MEMORY")
    
    solr_url: str = Field(default="http://localhost:8983/solr", alias="SOLR_URL")
    solr_collection: str = Field(default="search", alias="SOLR_COLLECTION")
    solr_get_all_fields_path: str = Field(
        default="admin/luke", alias="SOLR_GET_ALL_FIELDS"
    )

    solr_last_modified_field: str = Field(
        default="dc.date.accessioned", alias="SOLR_LAST_MODIFIED_FIELD"
    )

    enable_cache: bool = Field(default=True, alias="ENABLE_CACHE")
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")
    redis_db: int = Field(default=0, alias="REDIS_DB")
    redis_password: Optional[str] = Field(default=None, alias="REDIS_PASSWORD")
    redis_max_attempts: int = Field(default=3, alias="REDIS_MAX_ATTEMPTS")
    cache_namespace: str = Field(default="dspace-rag-namespace", alias="CACHE_NAMESPACE")
    cache_ttl_query_analysis: int = Field(
        default=3600, alias="CACHE_TTL_QUERY_ANALYSIS"
    )
    cache_ttl_embedding: int = Field(default=3600, alias="CACHE_TTL_EMBEDDING")
    cache_ttl_chat_rewrite: int = Field(default=3600, alias="CACHE_TTL_CHAT_REWRITE")
    cache_ttl_rag_answer: int = Field(default=3600, alias="CACHE_TTL_RAG_ANSWER")

    last_indexed_key: str = Field(
        default="rag:last_indexed_at", alias="LAST_INDEXED_KEY"
    )


class FlaskConfig(BaseSettings):
    model_config = _settings_config()

    host: str = Field(default="0.0.0.0", alias="FLASK_HOST")
    port: int = Field(default=5001, alias="FLASK_PORT")
    debug: bool = Field(default=True, alias="FLASK_DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_file: str = Field(default="./logs/rag-chatbot.log", alias="LOG_FILE")
    log_max_bytes: int = Field(default=10_485_760, alias="LOG_MAX_BYTES")
    log_backup_count: int = Field(default=7, alias="LOG_BACKUP_COUNT")


class AppConfig:
    def __init__(
        self,
        llm: Optional[LLMConfig] = None,
        retrieval: Optional[RetrievalConfig] = None,
        indexing: Optional[IndexingConfig] = None,
        storage: Optional[StorageConfig] = None,
        flask: Optional[FlaskConfig] = None,
        fields_path: Optional[Path] = None,
    ) -> None:
        self.llm = llm or LLMConfig()
        self.retrieval = retrieval or RetrievalConfig()
        self.indexing = indexing or IndexingConfig()
        self.storage = storage or StorageConfig()
        self.flask = flask or FlaskConfig()
        self.fields_path = Path(fields_path) if fields_path else _DEFAULT_FIELDS_PATH


    def get_chunk_size(self) -> int:
        if self.llm.use_sentence_transformers:
            return self.indexing.chunk_size_sentence_transformers
        return self.indexing.chunk_size_openai

    def get_chunk_overlap(self) -> int:
        size = self.get_chunk_size()
        return max(200, int(size * self.indexing.chunk_overlap_percentage))

    def get_min_similarity_score(self) -> float:
        return self.retrieval.get_min_similarity_score(
            self.llm.use_sentence_transformers
        )

    def validate(self) -> None:
        if not self.llm.use_sentence_transformers and not self.llm.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when USE_SENTENCE_TRANSFORMERS is false"
            )

        if self.indexing.content_extraction_strategy not in ("combined", "field_list"):
            raise ValueError(
                "CONTENT_EXTRACTION_STRATEGY must be 'combined' or 'field_list'"
            )

        if self.retrieval.parent_aggregation_strategy not in (
            "max_score",
            "mean_top_k",
            "sum_top_k",
        ):
            raise ValueError(
                "PARENT_AGGREGATION_STRATEGY must be one of "
                "'max_score', 'mean_top_k', 'sum_top_k'"
            )


_app_config_singleton: Optional[AppConfig] = None


def get_config() -> AppConfig:
    global _app_config_singleton
    if _app_config_singleton is None:
        _app_config_singleton = AppConfig()
    return _app_config_singleton


def reset_config_cache() -> None:
    global _app_config_singleton
    _app_config_singleton = None
