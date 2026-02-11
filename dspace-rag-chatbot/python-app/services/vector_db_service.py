from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, MatchText, PayloadSchemaType, Range, DatetimeRange
from typing import List, Dict, Any, Optional
from config import Config
from datetime import datetime
from dateutil import parser as date_parser
import uuid
import hashlib
import re
import traceback


class VectorDBService:
    def __init__(self):
        self.collection_name = Config.QDRANT_COLLECTION
        self.vector_size = None
        
        if Config.QDRANT_IN_MEMORY:
            # used for testing only
            self.client = QdrantClient(":memory:")
            print("Initialized Qdrant in-memory mode")
        else:
            try:
                self.client = QdrantClient(
                    host=Config.QDRANT_HOST,
                    port=Config.QDRANT_PORT,
                    timeout=10
                )

                # test connection
                self.client.get_collections()
                print(f"Connected to Qdrant server at {Config.QDRANT_HOST}:{Config.QDRANT_PORT}")
            except Exception as e:
                print(f"Could not connect to Qdrant server: {e}")
                print(f"Falling back to local storage at {Config.QDRANT_PATH}")
                self.client = QdrantClient(path=Config.QDRANT_PATH)
        
        self._ensure_collection()
    
    def _ensure_collection(self):
        try:
            collections = self.client.get_collections().collections
            exists = any(col.name == self.collection_name for col in collections)
            
            if exists:
                collection_info = self.client.get_collection(self.collection_name)
                self.vector_size = collection_info.config.params.vectors.size
                print(f"Loaded existing collection: {self.collection_name} (vector_size: {self.vector_size})")
                
                self._ensure_payload_indexes(collection_info)
            else:
                print(f"Collection {self.collection_name} will be created on first document add")
        except Exception as e:
            print(f"Error checking collection: {e}")
    
    def _ensure_payload_indexes(self, collection_info=None):
        try:
            if collection_info is None:
                collection_info = self.client.get_collection(self.collection_name)
            
            existing_indexes = set(collection_info.payload_schema.keys())
            
            for field in self.LIST_FIELDS:
                sanitized_field = self._sanitize_field_name(field)
                filter_field = f"{sanitized_field}_filter"
                if filter_field not in existing_indexes:
                    print(f"Creating missing TEXT index for: {filter_field}")
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name=filter_field,
                            field_schema=PayloadSchemaType.TEXT
                        )
                        print(f"Created TEXT index for: {filter_field}")
                    except Exception as e:
                        print(f"Could not create index for {filter_field}: {e}")
            
            for field in self.CASE_INSENSITIVE_TEXT_FIELDS:
                sanitized_field = self._sanitize_field_name(field)
                filter_field = f"{sanitized_field}_filter"
                if filter_field not in existing_indexes:
                    print(f"Creating missing TEXT index for: {filter_field}")
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name=filter_field,
                            field_schema=PayloadSchemaType.TEXT
                        )
                        print(f"Created TEXT index for: {filter_field}")
                    except Exception as e:
                        print(f"Could not create index for {filter_field}: {e}")
            
            for field in self.TEXT_INDEX_FIELDS:
                sanitized_field = self._sanitize_field_name(field)
                if sanitized_field not in existing_indexes:
                    print(f"Creating missing TEXT index for: {sanitized_field}")
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name=sanitized_field,
                            field_schema=PayloadSchemaType.TEXT
                        )
                        print(f"Created TEXT index for: {sanitized_field}")
                    except Exception as e:
                        print(f"Could not create index for {sanitized_field}: {e}")
        except Exception as e:
            print(f"Error ensuring payload indexes: {e}")
    
    def _create_collection_if_needed(self, vector_size: int):
        try:
            collections = self.client.get_collections().collections
            exists = any(col.name == self.collection_name for col in collections)
            
            if not exists:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE
                    )
                )
                self.vector_size = vector_size
                print(f"Created collection: {self.collection_name} with vector size {vector_size}")
                
                self._create_payload_indexes()
                
                return True
            return False
        except Exception as e:
            print(f"Error creating collection: {e}")
            return False
    
    def _create_payload_indexes(self):
        for field in self.LIST_FIELDS:
            sanitized_field = self._sanitize_field_name(field)
            filter_field = f"{sanitized_field}_filter"
            
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=filter_field,
                    field_schema=PayloadSchemaType.TEXT
                )
                print(f"Created TEXT index for: {filter_field}")
            except Exception as e:
                print(f"Could not create index for {filter_field}: {e}")
        
        for field in self.CASE_INSENSITIVE_TEXT_FIELDS:
            sanitized_field = self._sanitize_field_name(field)
            filter_field = f"{sanitized_field}_filter"
            
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=filter_field,
                    field_schema=PayloadSchemaType.TEXT
                )
                print(f"Created TEXT index for: {filter_field}")
            except Exception as e:
                print(f"Could not create index for {filter_field}: {e}")
        
        for field in self.TEXT_INDEX_FIELDS:
            sanitized_field = self._sanitize_field_name(field)
            
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=sanitized_field,
                    field_schema=PayloadSchemaType.TEXT
                )
                print(f"Created TEXT index for: {sanitized_field}")
            except Exception as e:
                print(f"Could not create index for {sanitized_field}: {e}")
    
    # fields stored as lists of lowercase strings for filtering
    LIST_FIELDS = {"author", "dc.subject"}
    
    # single text fields that need case-insensitive filtering
    # as it's done in Solr save original case (for display) and lowercase _filter version (for search)
    CASE_INSENSITIVE_TEXT_FIELDS = {"dc.publisher", "dc.type", "dc.language"}
    
    # TODO: additional fields that need text indexes for filtering (non-list fields), date for now is special case, refactor
    TEXT_INDEX_FIELDS = {"dc.date.issued_dt"}
    
    FILTERABLE_FIELDS = LIST_FIELDS | CASE_INSENSITIVE_TEXT_FIELDS

    METADATA_FIELDS = set(Config.META_DATA_FIELD_LIST)
    
    @staticmethod
    def _sanitize_field_name(field_name: str) -> str:
        # because Qdrant interprets . as nested path separators, replace . with _ for saving
        return field_name.replace('.', '_')
    
    @staticmethod
    def _convert_to_rfc3339(date_value: Any) -> Optional[str]:
        if not date_value:
            return None
        
        try:
            if isinstance(date_value, datetime):
                return date_value.strftime('%Y-%m-%dT%H:%M:%SZ')
            
            if isinstance(date_value, str):
                date_str = date_value.strip()
                
                if re.match(r'^\d{4}$', date_str):
                    return f"{date_str}-01-01T00:00:00Z"
                
                if re.match(r'^\d{4}-\d{2}$', date_str):
                    return f"{date_str}-01T00:00:00Z"
                
                if 'T' in date_str:
                    parsed = date_parser.parse(date_str)
                    return parsed.strftime('%Y-%m-%dT%H:%M:%SZ')
                
                parsed = date_parser.parse(date_str)
                return parsed.strftime('%Y-%m-%dT%H:%M:%SZ')
                
        except Exception as e:
            print(f"Warning: Could not convert date '{date_value}' to RFC3339: {e}")
            return None
        
        return None
    
    @classmethod
    def _clean_metadata_for_qdrant(cls, metadata: Dict[str, Any]) -> Dict[str, Any]:
        cleaned = {}
        
        # TODO: this can be improved, date is sometimes saved in dc.date.issued field and sometimes in dc.date.issued_dt
        has_issued_dt = "dc.date.issued_dt" in metadata
        
        for key, value in metadata.items():
            if value is None:
                continue
            
            sanitized_key = cls._sanitize_field_name(key)
            
            if key in cls.LIST_FIELDS:
                if isinstance(value, list):
                    cleaned[sanitized_key] = [str(v).strip() for v in value if v]
                    cleaned[f"{sanitized_key}_filter"] = [str(v).lower().strip() for v in value if v]
                elif isinstance(value, str):
                    cleaned[sanitized_key] = [value.strip()]
                    cleaned[f"{sanitized_key}_filter"] = [value.lower().strip()]
                else:
                    cleaned[sanitized_key] = [str(value).strip()]
                    cleaned[f"{sanitized_key}_filter"] = [str(value).lower().strip()]
            
            elif key in cls.CASE_INSENSITIVE_TEXT_FIELDS:
                if isinstance(value, list):
                    text_value = " ".join([str(v).strip() for v in value if v])
                else:
                    text_value = str(value).strip() if value else ""
                
                if text_value:
                    cleaned[sanitized_key] = text_value
                    cleaned[f"{sanitized_key}_filter"] = text_value.lower()
            
            elif key == "dc.date.issued_dt":
                cleaned[sanitized_key] = value
            
            elif key == "dc.date.issued":
                if not has_issued_dt:
                    rfc3339_date = cls._convert_to_rfc3339(value)
                    if rfc3339_date:
                        cleaned["dc_date_issued_dt"] = rfc3339_date
                
                if isinstance(value, list):
                    cleaned[sanitized_key] = str(value[0]) if value else ""
                else:
                    cleaned[sanitized_key] = str(value) if value else ""
            
            # TODO: extract to another list const, these are special cases
            elif key in ["dc.title", "dc.description.abstract"]:
                if isinstance(value, list):
                    if len(value) == 1:
                        cleaned[sanitized_key] = str(value[0])
                    else:
                        cleaned[sanitized_key] = " ".join([str(v) for v in value if v])
                else:
                    cleaned[sanitized_key] = str(value)
            
            elif isinstance(value, (int, float)):
                cleaned[sanitized_key] = value
            
            elif isinstance(value, bool):
                cleaned[sanitized_key] = value
            
            elif isinstance(value, str):
                cleaned[sanitized_key] = value
            
            # TODO: extract to helper function, reuse
            # handle lists that are not list fields
            elif isinstance(value, list):
                if len(value) == 1:
                    cleaned[sanitized_key] = str(value[0])
                else:
                    cleaned[sanitized_key] = " ".join([str(v) for v in value if v])
            
            else:
                cleaned[sanitized_key] = str(value)
        
        return cleaned
    
    # todo refactor method, move to separate helper/utils functions
    @classmethod
    def _build_qdrant_filter(cls, metadata_filters: Dict[str, Any]) -> Filter:
        # using AND operator between different fields
        # TODO: check results for OR operator
        must_conditions = []  
        
        for field, value in metadata_filters.items():
            if not value:
                continue
            
            sanitized_field = cls._sanitize_field_name(field)
            
            is_filterable_field = field in cls.FILTERABLE_FIELDS
            filter_field = f"{sanitized_field}_filter" if is_filterable_field else sanitized_field
            
            if isinstance(value, dict) and ('from' in value or 'to' in value):
                range_kwargs = {}
                if 'from' in value and value['from']:
                    from_val = str(value['from'])

                    if re.match(r'^\d{4}$', from_val):
                        from_val = f"{from_val}-01-01T00:00:00Z"

                    range_kwargs['gte'] = date_parser.parse(from_val)
                if 'to' in value and value['to']:
                    to_val = str(value['to'])

                    if re.match(r'^\d{4}$', to_val):
                        to_val = f"{to_val}-12-31T23:59:59Z"

                    range_kwargs['lte'] = date_parser.parse(to_val)
                
                if range_kwargs:
                    must_conditions.append(
                        FieldCondition(
                            key=filter_field,
                            range=DatetimeRange(**range_kwargs)
                        )
                    )
            elif isinstance(value, list):
                or_conditions = []
                for val in value:
                    if isinstance(val, str):
                        match_val = val.lower().strip() if is_filterable_field else val
                        or_conditions.append(
                            FieldCondition(
                                key=filter_field,
                                match=MatchText(text=match_val)
                            )
                        )
                    else:
                        or_conditions.append(
                            FieldCondition(
                                key=filter_field,
                                match=MatchValue(value=val)
                            )
                        )
                
                if or_conditions:
                    must_conditions.append(
                        Filter(should=or_conditions)
                    )
            elif isinstance(value, str):
                match_val = value.lower().strip() if is_filterable_field else value
                must_conditions.append(
                    FieldCondition(
                        key=filter_field,
                        match=MatchText(text=match_val)
                    )
                )
            else:
                must_conditions.append(
                    FieldCondition(
                        key=filter_field,
                        match=MatchValue(value=value)
                    )
                )
        
        if must_conditions:
            result_filter = Filter(must=must_conditions)
            return result_filter
        
        return None
    
    def add_documents(self, 
                     content_data: List[str], 
                     embeddings: List[List[float]], 
                     solr_ids: List[str],
                     metadatas: Optional[List[Dict[str, Any]]] = None) -> bool:

        try:
            if metadatas is None:
                metadatas = [{} for _ in range(len(content_data))]
            
            if self.vector_size is None and len(embeddings) > 0:
                self.vector_size = len(embeddings[0])
                self._create_collection_if_needed(self.vector_size)
            
            points = []
            for i, solr_id in enumerate(solr_ids):
                metadata = metadatas[i] if i < len(metadatas) else {}
                metadata["solr_id"] = solr_id
                metadata["content"] = content_data[i]
                
                cleaned_metadata = self._clean_metadata_for_qdrant(metadata)
                
                hash_obj = hashlib.md5(solr_id.encode('utf-8'))
                hash_hex = hash_obj.hexdigest()
                point_uuid = str(uuid.UUID(hash_hex))
                
                point = PointStruct(
                    id=point_uuid,
                    vector=embeddings[i],
                    payload=cleaned_metadata
                )
                points.append(point)
            
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            print(f"Added {len(content_data)} documents to Qdrant")
            return True
        except Exception as e:
            print(f"Error adding documents to vector database: {e}")
            traceback.print_exc()
            return False
    
    def query(self, 
             query_embedding: List[float], 
             n_results: int = 5,
             offset: int = 0,
             score_threshold: Optional[float] = None, #minimum cosine similarity score 0-1
             metadata_filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            qdrant_filter = None
            if metadata_filters:
                qdrant_filter = self._build_qdrant_filter(metadata_filters)
            
            print(f"query: qdrant_filter={qdrant_filter}")
            
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=qdrant_filter,
                limit=n_results,
                offset=offset,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=False
            )
            
            print(f"query: search returned {len(search_result)} results")
            
            documents = []
            similarity_scores = []
            metadatas = []
            ids = []
            
            for hit in search_result:
                content = hit.payload.get('content', '')
                documents.append(content)
                
                similarity_scores.append(hit.score)
                
                metadata = dict(hit.payload)
                if 'content' in metadata:
                    del metadata['content']
                metadatas.append(metadata)
                
                ids.append(hit.id)
            
            return {
                'documents': documents,
                'similarity_scores': similarity_scores,
                'metadatas': metadatas,
                'ids': ids,
                'offset': offset,
                'limit': n_results,
                'total_fetched': len(documents)
            }
        except Exception as e:
            print(f"Error querying vector database: {e}")
            traceback.print_exc()
            return {
                'documents': [],
                'similarity_scores': [],
                'metadatas': [],
                'ids': [],
                'offset': offset,
                'limit': n_results,
                'total_fetched': 0
            }
    
    def query_by_filter(self,
                       n_results: int = 10,
                       offset: int = 0,
                       metadata_filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            qdrant_filter = None
            if metadata_filters:
                qdrant_filter = self._build_qdrant_filter(metadata_filters)
            
            print(f"query_by_filter: qdrant_filter={qdrant_filter}")
            
            if not qdrant_filter:
                print("query_by_filter: No filter, returning empty")
                return {
                    'documents': [],
                    'similarity_scores': [],
                    'metadatas': [],
                    'ids': [],
                    'offset': offset,
                    'limit': n_results,
                    'total_fetched': 0,
                    'has_more': False,
                    'total_matching': 0
                }
            
            count_result = self.client.count(
                collection_name=self.collection_name,
                count_filter=qdrant_filter,
                exact=True
            )
            total_matching = count_result.count
            
            scroll_result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=qdrant_filter,
                limit=n_results,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            points, next_page_offset = scroll_result
            
            documents = []
            similarity_scores = []
            metadatas = []
            ids = []
            
            for point in points:
                content = point.payload.get('content', '')
                documents.append(content)
                
                similarity_scores.append(1.0)
                
                metadata = dict(point.payload)
                if 'content' in metadata:
                    del metadata['content']
                metadatas.append(metadata)
                
                ids.append(point.id)
            
            has_more = (offset + len(points)) < total_matching
            
            return {
                'documents': documents,
                'similarity_scores': similarity_scores,
                'metadatas': metadatas,
                'ids': ids,
                'offset': offset,
                'limit': n_results,
                'total_fetched': len(documents),
                'has_more': has_more,
                'total_matching': total_matching
            }
        except Exception as e:
            print(f"Error in query_by_filter: {e}")
            traceback.print_exc()
            return {
                'documents': [],
                'similarity_scores': [],
                'metadatas': [],
                'ids': [],
                'offset': offset,
                'limit': n_results,
                'total_fetched': 0,
                'has_more': False,
                'total_matching': 0
            }
    
    def get_by_solr_id(self, solr_id: str) -> Optional[Dict[str, Any]]:
        try:
            result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="solr_id",
                            match=MatchValue(value=solr_id)
                        )
                    ]
                ),
                limit=1,
                with_payload=True,
                with_vectors=False
            )
            
            points, _ = result
            
            if points:
                point = points[0]
                content = point.payload.get('content', '')
                metadata = dict(point.payload)
                if 'content' in metadata:
                    del metadata['content']
                
                return {
                    'id': str(point.id),
                    'document': content,
                    'metadata': metadata
                }
            return None
        except Exception as e:
            print(f"Error retrieving document by Solr ID: {e}")
            return None
    
    
    def get_chunks_by_parent_id(self, parent_doc_id: str) -> List[Dict[str, Any]]:
        try:
            result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="parent_doc_id",
                            match=MatchValue(value=parent_doc_id)
                        )
                    ]
                ),
                limit=1000,  # TODO: should not exceed more than few hunderd, maybe extract and check if needs to be greater in testing
                with_payload=True,
                with_vectors=False
            )
            
            points, _ = result
            
            chunks = []
            for point in points:
                content = point.payload.get('content', '')
                metadata = dict(point.payload)
                if 'content' in metadata:
                    del metadata['content']
                
                chunk_index = metadata.get('chunk_index', 0)
                
                chunks.append({
                    'id': str(point.id),
                    'document': content,
                    'metadata': metadata,
                    'chunk_index': chunk_index
                })
            
            chunks.sort(key=lambda x: x['chunk_index'])
            
            return chunks
        except Exception as e:
            print(f"Error retrieving chunks by parent ID {parent_doc_id}: {e}")
            traceback.print_exc()
            return []
    
    def get_count(self) -> int:
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return collection_info.points_count
        except Exception as e:
            print(f"Error getting count: {e}")
            return 0
    
    def clear_collection(self) -> bool:
        try:
            try:
                self.client.delete_collection(collection_name=self.collection_name)
            except Exception as e:
                print(f"Error clearing collection: {e}")
                pass
            
            self.vector_size = None
            print("Cleared vector database collection")
            return True
        except Exception as e:
            print(f"Error clearing collection: {e}")
            return False
