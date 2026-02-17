import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4-turbo-preview')
    OPENAI_EMBEDDING_MODEL = os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
    OPENAI_QUERY_ANALYSIS_MODEL = os.getenv('OPENAI_QUERY_ANALYSIS_MODEL', 'gpt-4o-mini')
    
    USE_SENTENCE_TRANSFORMERS = os.getenv('USE_SENTENCE_TRANSFORMERS', 'false').lower() == 'true'
    SENTENCE_TRANSFORMER_MODEL = os.getenv('SENTENCE_TRANSFORMER_MODEL', 'all-MiniLM-L6-v2')
    
    SOLR_URL = os.getenv('SOLR_URL', 'http://localhost:8983/solr')
    SOLR_COLLECTION = os.getenv('SOLR_COLLECTION', 'search')
    SOLR_GET_ALL_FIELDS_PATH = os.getenv('SOLR_GET_ALL_FIELDS', 'admin/luke')
    
    QDRANT_HOST = os.getenv('QDRANT_HOST', 'localhost')
    QDRANT_PORT = int(os.getenv('QDRANT_PORT', 6333))
    QDRANT_COLLECTION = os.getenv('QDRANT_COLLECTION', 'dspace_documents')
    QDRANT_PATH = os.getenv('QDRANT_PATH', './qdrant_storage')
    QDRANT_IN_MEMORY = os.getenv('QDRANT_IN_MEMORY', 'false').lower() == 'true'
    
    FLASK_PORT = int(os.getenv('FLASK_PORT', 5001))
    FLASK_HOST = os.getenv('FLASK_HOST', '0.0.0.0')
    FLASK_DEBUG = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    
    MAX_RETRIEVED_DOCS = int(os.getenv('MAX_RETRIEVED_DOCS', 10))
    TEMPERATURE = float(os.getenv('TEMPERATURE', 0.3))
    
    ENABLE_METADATA_FILTERING = os.getenv('ENABLE_METADATA_FILTERING', 'true').lower() == 'true'
    
    ENABLE_CHUNKING = os.getenv('ENABLE_CHUNKING', 'true').lower() == 'true'
    
    CHUNK_SIZE_OPENAI = int(os.getenv('CHUNK_SIZE_OPENAI', 6000))
    CHUNK_SIZE_SENTENCE_TRANSFORMERS = int(os.getenv('CHUNK_SIZE_SENTENCE_TRANSFORMERS', 1500))
    
    CHUNK_OVERLAP_PERCENTAGE = float(os.getenv('CHUNK_OVERLAP_PERCENTAGE', 0.1))
    
    MIN_CHUNK_SIZE = int(os.getenv('MIN_CHUNK_SIZE', 50))
    
    RETRIEVE_FULL_DOCUMENT = os.getenv('RETRIEVE_FULL_DOCUMENT', 'true').lower() == 'true'
    
    ENABLE_HYBRID_SEARCH = os.getenv('ENABLE_HYBRID_SEARCH', 'true').lower() == 'true'
    HYBRID_VECTOR_RESULTS = int(os.getenv('HYBRID_VECTOR_RESULTS', 30))
    HYBRID_BM25_RESULTS = int(os.getenv('HYBRID_BM25_RESULTS', 30))
    RRF_K = int(os.getenv('RRF_K', 20))
    SOLR_BM25_QUERY_FIELDS = os.getenv(
        'SOLR_BM25_QUERY_FIELDS',
        'dc.title^3 dc.description.abstract^2 fulltext dc.subject^2 author^2'
    )

    CONTENT_EXTRACTION_STRATEGY = os.getenv('CONTENT_EXTRACTION_STRATEGY', 'field_list')
    
    EXTRACTION_FIELD_LIST = os.getenv(
        'EXTRACTION_FIELD_LIST', 
        'dc.title,dc.description.abstract,fulltext,dc.subject'
    ).split(',')
    
    META_DATA_FIELD_LIST = os.getenv(
        'META_DATA_FIELD_LIST',
        'author,dc.title,dc.description.abstract,dc.subject,dc.date.issued_dt,dc.publisher,dc.language'
    ).split(',')
    

    FIELD_SEMANTIC_MAPPING_STR = os.getenv(
        'FIELD_SEMANTIC_MAPPING',
        'dc.title:Title,dc.description.abstract:Abstract,fulltext:Full Text,dc.subject:Subjects,author:Authors,dc.contributor:Contributors,dc.date.issued_dt:Publication Date,dc.description:Description,dc.publisher:Publisher'
    )
    
    FIELD_SEMANTIC_MAPPING = {}
    if FIELD_SEMANTIC_MAPPING_STR:
        for mapping in FIELD_SEMANTIC_MAPPING_STR.split(','):
            if ':' in mapping:
                field_name, semantic_label = mapping.split(':', 1)
                FIELD_SEMANTIC_MAPPING[field_name.strip()] = semantic_label.strip()
    
    DEFAULT_PAGE_SIZE = int(os.getenv('DEFAULT_PAGE_SIZE', 10))
    MAX_PAGE_SIZE = int(os.getenv('MAX_PAGE_SIZE', 50))
    
    MAX_CONTEXT_TOKENS = int(os.getenv('MAX_CONTEXT_TOKENS', 6000))
    
    ENABLE_CACHE = os.getenv('ENABLE_CACHE', 'true').lower() == 'true'
    REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
    REDIS_PORT = int(os.getenv('REDIS_PORT', 6379))
    REDIS_DB = int(os.getenv('REDIS_DB', 0))
    REDIS_PASSWORD = os.getenv('REDIS_PASSWORD', None)
    CACHE_TTL_QUERY_ANALYSIS = int(os.getenv('CACHE_TTL_QUERY_ANALYSIS', 3600))
    CACHE_TTL_EMBEDDING = int(os.getenv('CACHE_TTL_EMBEDDING', 3600))
    
    MIN_SIMILARITY_SCORE_OPENAI = float(os.getenv('MIN_SIMILARITY_SCORE_OPENAI', '0.35'))
    
    MIN_SIMILARITY_SCORE_SENTENCE_TRANSFORMERS = float(os.getenv('MIN_SIMILARITY_SCORE_SENTENCE_TRANSFORMERS', '0.25'))
    
    @classmethod
    def get_chunk_size(cls):
        if cls.USE_SENTENCE_TRANSFORMERS:
            return cls.CHUNK_SIZE_SENTENCE_TRANSFORMERS
        else:
            return cls.CHUNK_SIZE_OPENAI
    
    @classmethod
    def get_chunk_overlap(cls):
        chunk_size = cls.get_chunk_size()
        calculated_overlap = int(chunk_size * cls.CHUNK_OVERLAP_PERCENTAGE)

        return max(200, calculated_overlap)
    
    @classmethod
    def get_min_similarity_score(cls):
        if cls.USE_SENTENCE_TRANSFORMERS:
            return cls.MIN_SIMILARITY_SCORE_SENTENCE_TRANSFORMERS
        else:
            return cls.MIN_SIMILARITY_SCORE_OPENAI
    
    @classmethod
    def validate(cls):
        if not cls.USE_SENTENCE_TRANSFORMERS and not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when not using sentence transformers")
        
        if cls.CONTENT_EXTRACTION_STRATEGY not in ['combined', 'field_list']:
            raise ValueError("CONTENT_EXTRACTION_STRATEGY must be 'combined' or 'field_list'")
        
        return True

