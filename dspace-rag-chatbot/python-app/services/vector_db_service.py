import hashlib
import logging
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from dateutil import parser as date_parser
from qdrant_client import QdrantClient
from qdrant_client.models import (
    DatetimeRange,
    Distance,
    FieldCondition,
    Filter,
    MatchText,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from config import AppConfig, FieldsConfig
from services.filter_normalization import (
    DATE_FILTER_FIELDS,
    normalize_metadata_filters,
)
from services.search_contract import serialize_search_error, status_for_hits

logger = logging.getLogger(__name__)


class VectorDBService:
    # fields that merge multi-value into one string
    TITLE_LIKE_FIELDS = {"dc.title", "dc.description.abstract"}

    def __init__(self, config: AppConfig, fields: FieldsConfig) -> None:
        self._config = config
        self._fields = fields

        storage = config.storage
        self.collection_name = storage.qdrant_collection
        self.vector_size: Optional[int] = None
        self._chunks_page_size = config.retrieval.chunks_scroll_page_size

        self._list_fields = set(fields.filterable_list_fields)
        self._case_insensitive_text_fields = set(fields.case_insensitive_text_fields)
        self._text_index_fields = set(fields.text_index_fields)
        self._filterable_fields = (
            self._list_fields | self._case_insensitive_text_fields
        )
        self._metadata_fields = set(fields.metadata_fields)

        if storage.qdrant_in_memory:
            # used for testing only
            self.client = QdrantClient(":memory:")
            logger.info("Initialized Qdrant in-memory mode")
        else:
            try:
                self.client = QdrantClient(
                    host=storage.qdrant_host,
                    port=storage.qdrant_port,
                    timeout=10,
                )
                self.client.get_collections()
                logger.info(
                    "Connected to Qdrant server at %s:%s",
                    storage.qdrant_host,
                    storage.qdrant_port,
                )
            except Exception as e:
                logger.warning("Could not connect to Qdrant server: %s", e)
                logger.warning("Falling back to local storage at %s", storage.qdrant_path)
                self.client = QdrantClient(path=storage.qdrant_path)

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        try:
            collections = self.client.get_collections().collections
            exists = any(col.name == self.collection_name for col in collections)

            if exists:
                collection_info = self.client.get_collection(self.collection_name)
                self.vector_size = collection_info.config.params.vectors.size
                logger.info(
                    "Loaded existing collection: %s (vector_size: %s)",
                    self.collection_name,
                    self.vector_size,
                )

                self._ensure_payload_indexes(collection_info)
            else:
                logger.info(
                    "Collection %s will be created on first document add",
                    self.collection_name,
                )
        except Exception as e:
            logger.error("Error checking collection: %s", e, exc_info=True)

    def _ensure_payload_indexes(self, collection_info=None) -> None:
        try:
            if collection_info is None:
                collection_info = self.client.get_collection(self.collection_name)

            existing_indexes = set(collection_info.payload_schema.keys())

            for field in self._list_fields:
                sanitized_field = self._sanitize_field_name(field)
                filter_field = f"{sanitized_field}_filter"
                if filter_field not in existing_indexes:
                    logger.info("Creating missing TEXT index for: %s", filter_field)
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name=filter_field,
                            field_schema=PayloadSchemaType.TEXT,
                        )
                        logger.info("Created TEXT index for: %s", filter_field)
                    except Exception as e:
                        logger.warning("Could not create index for %s: %s", filter_field, e)

            for field in self._case_insensitive_text_fields:
                sanitized_field = self._sanitize_field_name(field)
                filter_field = f"{sanitized_field}_filter"
                if filter_field not in existing_indexes:
                    logger.info("Creating missing TEXT index for: %s", filter_field)
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name=filter_field,
                            field_schema=PayloadSchemaType.TEXT,
                        )
                        logger.info("Created TEXT index for: %s", filter_field)
                    except Exception as e:
                        logger.warning("Could not create index for %s: %s", filter_field, e)

            for field in self._text_index_fields:
                sanitized_field = self._sanitize_field_name(field)
                if sanitized_field not in existing_indexes:
                    logger.info("Creating missing TEXT index for: %s", sanitized_field)
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name=sanitized_field,
                            field_schema=PayloadSchemaType.TEXT,
                        )
                        logger.info("Created TEXT index for: %s", sanitized_field)
                    except Exception as e:
                        logger.warning("Could not create index for %s: %s", sanitized_field, e)
        except Exception as e:
            logger.error("Error ensuring payload indexes: %s", e, exc_info=True)

    def _create_collection_if_needed(self, vector_size: int) -> bool:
        try:
            collections = self.client.get_collections().collections
            exists = any(col.name == self.collection_name for col in collections)

            if not exists:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE,
                    ),
                )
                self.vector_size = vector_size
                logger.info(
                    "Created collection: %s with vector size %s",
                    self.collection_name,
                    vector_size,
                )

                self._create_payload_indexes()

                return True
            return False
        except Exception as e:
            logger.error("Error creating collection: %s", e, exc_info=True)
            return False

    def _create_payload_indexes(self) -> None:
        for field in self._list_fields:
            sanitized_field = self._sanitize_field_name(field)
            filter_field = f"{sanitized_field}_filter"

            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=filter_field,
                    field_schema=PayloadSchemaType.TEXT,
                )
                logger.info("Created TEXT index for: %s", filter_field)
            except Exception as e:
                logger.warning("Could not create index for %s: %s", filter_field, e)

        for field in self._case_insensitive_text_fields:
            sanitized_field = self._sanitize_field_name(field)
            filter_field = f"{sanitized_field}_filter"

            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=filter_field,
                    field_schema=PayloadSchemaType.TEXT,
                )
                logger.info("Created TEXT index for: %s", filter_field)
            except Exception as e:
                logger.warning("Could not create index for %s: %s", filter_field, e)

        for field in self._text_index_fields:
            sanitized_field = self._sanitize_field_name(field)

            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=sanitized_field,
                    field_schema=PayloadSchemaType.TEXT,
                )
                logger.info("Created TEXT index for: %s", sanitized_field)
            except Exception as e:
                logger.warning("Could not create index for %s: %s", sanitized_field, e)

    @staticmethod
    def _sanitize_field_name(field_name: str) -> str:
        # qdrant treats '.' as a nested-path separator so must map to '_' in order to work
        return field_name.replace(".", "_")

    @staticmethod
    def _convert_to_rfc3339(date_value: Any) -> Optional[str]:
        if not date_value:
            return None

        try:
            if isinstance(date_value, datetime):
                return date_value.strftime("%Y-%m-%dT%H:%M:%SZ")

            if isinstance(date_value, str):
                date_str = date_value.strip()

                if re.match(r"^\d{4}$", date_str):
                    return f"{date_str}-01-01T00:00:00Z"

                if re.match(r"^\d{4}-\d{2}$", date_str):
                    return f"{date_str}-01T00:00:00Z"

                if "T" in date_str:
                    parsed = date_parser.parse(date_str)
                    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")

                parsed = date_parser.parse(date_str)
                return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")

        except Exception as e:
            logger.warning("Could not convert date '%s' to RFC3339: %s", date_value, e)
            return None

        return None

    @staticmethod
    def _handle_list_field(
        cleaned: Dict[str, Any],
        sanitized_key: str,
        value: Any,
    ) -> None:
        if isinstance(value, list):
            cleaned[sanitized_key] = [str(v).strip() for v in value if v]
            cleaned[f"{sanitized_key}_filter"] = [
                str(v).lower().strip() for v in value if v
            ]
        else:
            cleaned[sanitized_key] = [str(value).strip()]
            cleaned[f"{sanitized_key}_filter"] = [str(value).lower().strip()]

    @staticmethod
    def _handle_case_insensitive_field(
        cleaned: Dict[str, Any],
        sanitized_key: str,
        value: Any,
    ) -> None:
        if isinstance(value, list):
            text_value = " ".join([str(v).strip() for v in value if v])
        else:
            text_value = str(value).strip() if value else ""
        if text_value:
            cleaned[sanitized_key] = text_value
            cleaned[f"{sanitized_key}_filter"] = text_value.lower()

    @staticmethod
    def _handle_iso_date_field(
        cleaned: Dict[str, Any],
        sanitized_key: str,
        value: Any,
    ) -> None:
        cleaned[sanitized_key] = value

    @classmethod
    def _handle_legacy_date_field(
        cls,
        cleaned: Dict[str, Any],
        sanitized_key: str,
        value: Any,
        *,
        has_iso_counterpart: bool,
    ) -> None:
        if not has_iso_counterpart:
            rfc3339_date = cls._convert_to_rfc3339(value)
            if rfc3339_date:
                cleaned["dc_date_issued_dt"] = rfc3339_date
        if isinstance(value, list):
            cleaned[sanitized_key] = str(value[0]) if value else ""
        else:
            cleaned[sanitized_key] = str(value) if value else ""

    @staticmethod
    def _handle_title_like_field(
        cleaned: Dict[str, Any],
        sanitized_key: str,
        value: Any,
    ) -> None:
        if isinstance(value, list):
            if len(value) == 1:
                cleaned[sanitized_key] = str(value[0])
            else:
                cleaned[sanitized_key] = " ".join([str(v) for v in value if v])
        else:
            cleaned[sanitized_key] = str(value)

    @staticmethod
    def _handle_generic_field(
        cleaned: Dict[str, Any],
        sanitized_key: str,
        value: Any,
    ) -> None:
        if isinstance(value, bool):
            cleaned[sanitized_key] = value
        elif isinstance(value, (int, float)):
            cleaned[sanitized_key] = value
        elif isinstance(value, str):
            cleaned[sanitized_key] = value
        elif isinstance(value, list):
            if len(value) == 1:
                cleaned[sanitized_key] = str(value[0])
            else:
                cleaned[sanitized_key] = " ".join([str(v) for v in value if v])
        else:
            cleaned[sanitized_key] = str(value)

    def _clean_metadata_for_qdrant(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        cleaned: Dict[str, Any] = {}
        has_issued_dt = "dc.date.issued_dt" in metadata

        for key, value in metadata.items():
            if value is None:
                continue
            sanitized_key = self._sanitize_field_name(key)

            if key in self._list_fields:
                self._handle_list_field(cleaned, sanitized_key, value)
            elif key in self._case_insensitive_text_fields:
                self._handle_case_insensitive_field(cleaned, sanitized_key, value)
            elif key == "dc.date.issued_dt":
                self._handle_iso_date_field(cleaned, sanitized_key, value)
            elif key == "dc.date.issued":
                self._handle_legacy_date_field(
                    cleaned,
                    sanitized_key,
                    value,
                    has_iso_counterpart=has_issued_dt,
                )
            elif key in self.TITLE_LIKE_FIELDS:
                self._handle_title_like_field(cleaned, sanitized_key, value)
            else:
                self._handle_generic_field(cleaned, sanitized_key, value)

        return cleaned

    def _resolve_filter_key(self, field: str) -> Tuple[str, bool]:
        sanitized_field = self._sanitize_field_name(field)
        is_filterable_field = field in self._filterable_fields
        filter_field = (
            f"{sanitized_field}_filter" if is_filterable_field else sanitized_field
        )
        return filter_field, is_filterable_field

    def _build_range_condition(
        self, field: str, value: Dict[str, Any]
    ) -> Optional[FieldCondition]:
        filter_field, _ = self._resolve_filter_key(field)
        range_kwargs: Dict[str, Any] = {}
        if value.get("from"):
            from_val = str(value["from"])
            if re.match(r"^\d{4}$", from_val):
                from_val = f"{from_val}-01-01T00:00:00Z"
            range_kwargs["gte"] = date_parser.parse(from_val)
        if value.get("to"):
            to_val = str(value["to"])
            if re.match(r"^\d{4}$", to_val):
                to_val = f"{to_val}-12-31T23:59:59Z"
            range_kwargs["lte"] = date_parser.parse(to_val)
        if not range_kwargs:
            return None
        return FieldCondition(
            key=filter_field, range=DatetimeRange(**range_kwargs)
        )

    def _build_value_condition(self, field: str, value: Any) -> FieldCondition:
        filter_field, _ = self._resolve_filter_key(field)
        return FieldCondition(key=filter_field, match=MatchValue(value=value))

    def _build_string_condition(self, field: str, value: str) -> FieldCondition:
        filter_field, is_filterable_field = self._resolve_filter_key(field)
        match_val = value.lower().strip() if is_filterable_field else value
        return FieldCondition(key=filter_field, match=MatchText(text=match_val))

    def _build_list_condition(
        self, field: str, values: List[Any]
    ) -> Optional[Filter]:
        filter_field, is_filterable_field = self._resolve_filter_key(field)
        or_conditions: List[FieldCondition] = []
        for val in values:
            if isinstance(val, str):
                match_val = val.lower().strip() if is_filterable_field else val
                or_conditions.append(
                    FieldCondition(key=filter_field, match=MatchText(text=match_val))
                )
            else:
                or_conditions.append(
                    FieldCondition(key=filter_field, match=MatchValue(value=val))
                )
        if not or_conditions:
            return None
        return Filter(should=or_conditions)

    def _build_date_condition(self, field: str, value: Any) -> Optional[Any]:
        if isinstance(value, dict) and ("from" in value or "to" in value):
            return self._build_range_condition(field, value)
        if isinstance(value, list):
            alternatives: List[Any] = []
            for item in value:
                if item is None or item == "":
                    continue
                if isinstance(item, dict) and ("from" in item or "to" in item):
                    condition = self._build_range_condition(field, item)
                elif isinstance(item, str):
                    condition = self._build_string_condition(field, item)
                else:
                    condition = self._build_value_condition(field, item)
                if condition is not None:
                    alternatives.append(condition)
            return Filter(should=alternatives) if alternatives else None
        if isinstance(value, str):
            return self._build_string_condition(field, value)
        return self._build_value_condition(field, value)

    def _build_qdrant_filter(
        self, metadata_filters: Dict[str, Any]
    ) -> Optional[Filter]:
        must_conditions: List[Any] = []
        normalized_filters = normalize_metadata_filters(metadata_filters)
        for field, value in normalized_filters.items():
            if not value:
                continue

            if field in DATE_FILTER_FIELDS:
                cond = self._build_date_condition(field, value)
                if cond:
                    must_conditions.append(cond)
            elif isinstance(value, dict) and ("from" in value or "to" in value):
                cond = self._build_range_condition(field, value)
                if cond:
                    must_conditions.append(cond)
            elif isinstance(value, list):
                cond = self._build_list_condition(field, value)
                if cond:
                    must_conditions.append(cond)
            elif isinstance(value, str):
                must_conditions.append(self._build_string_condition(field, value))
            else:
                must_conditions.append(self._build_value_condition(field, value))

        if must_conditions:
            return Filter(must=must_conditions)
        return None

    def add_documents(
        self,
        content_data: List[str],
        embeddings: List[List[float]],
        solr_ids: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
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

                hash_obj = hashlib.md5(solr_id.encode("utf-8"))
                hash_hex = hash_obj.hexdigest()
                point_uuid = str(uuid.UUID(hash_hex))

                point = PointStruct(
                    id=point_uuid,
                    vector=embeddings[i],
                    payload=cleaned_metadata,
                )
                points.append(point)

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )

            logger.info("Added %d documents to Qdrant", len(content_data))
            return True
        except Exception as e:
            logger.error("Error adding documents to vector database: %s", e, exc_info=True)
            return False

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        offset: int = 0,
        score_threshold: Optional[float] = None,  # min cosine similarity 0-1
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        normalized_filters: Dict[str, Any] = {}
        try:
            normalized_filters = normalize_metadata_filters(metadata_filters)
            qdrant_filter = None
            if normalized_filters:
                qdrant_filter = self._build_qdrant_filter(normalized_filters)

            logger.debug("query: qdrant_filter=%s", qdrant_filter)

            search_response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                query_filter=qdrant_filter,
                limit=n_results,
                offset=offset,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=False,
            )
            search_result = getattr(search_response, "points", search_response)

            logger.debug("query: search returned %d results", len(search_result))

            documents: List[str] = []
            similarity_scores: List[float] = []
            metadatas: List[Dict[str, Any]] = []
            ids: List[Any] = []

            for hit in search_result:
                content = hit.payload.get("content", "")
                documents.append(content)

                similarity_scores.append(hit.score)

                metadata = dict(hit.payload)
                if "content" in metadata:
                    del metadata["content"]
                metadatas.append(metadata)

                ids.append(hit.id)

            return {
                "documents": documents,
                "similarity_scores": similarity_scores,
                "metadatas": metadatas,
                "ids": ids,
                "offset": offset,
                "limit": n_results,
                "total_fetched": len(documents),
                "normalized_filters": normalized_filters,
                "status": status_for_hits(len(documents)),
                "error": None,
            }
        except Exception as e:
            logger.error("Error querying vector database: %s", e, exc_info=True)
            return {
                "documents": [],
                "similarity_scores": [],
                "metadatas": [],
                "ids": [],
                "offset": offset,
                "limit": n_results,
                "total_fetched": 0,
                "normalized_filters": normalized_filters,
                "status": "error",
                "error": serialize_search_error(e),
            }

    def query_by_filter(
        self,
        n_results: int = 10,
        offset: int = 0,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        normalized_filters: Dict[str, Any] = {}
        try:
            normalized_filters = normalize_metadata_filters(metadata_filters)
            qdrant_filter = None
            if normalized_filters:
                qdrant_filter = self._build_qdrant_filter(normalized_filters)

            logger.debug("query_by_filter: qdrant_filter=%s", qdrant_filter)

            if not qdrant_filter:
                logger.info("query_by_filter: No filter, returning empty")
                return {
                    "documents": [],
                    "similarity_scores": [],
                    "metadatas": [],
                    "ids": [],
                    "offset": offset,
                    "limit": n_results,
                    "total_fetched": 0,
                    "has_more": False,
                    "total_matching": 0,
                    "normalized_filters": normalized_filters,
                    "status": "zero_hits",
                    "error": None,
                }

            count_result = self.client.count(
                collection_name=self.collection_name,
                count_filter=qdrant_filter,
                exact=True,
            )
            total_matching = count_result.count

            fetch_limit = min(n_results * 3, max(n_results, 64))
            scroll_result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=qdrant_filter,
                limit=fetch_limit,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            points, _ = scroll_result

            points = sorted(
                points,
                key=lambda p: (p.payload or {}).get("dc_title", "").lower(),
            )
            points.sort(
                key=lambda p: (p.payload or {}).get("dc_date_issued_dt", ""),
                reverse=True,
            )
            points = points[:n_results]

            documents: List[str] = []
            similarity_scores: List[float] = []
            metadatas: List[Dict[str, Any]] = []
            ids: List[Any] = []

            num_points = len(points)
            for i, point in enumerate(points):
                content = point.payload.get("content", "")
                documents.append(content)

                denom = max(num_points, 1)
                similarity_scores.append((num_points - i) / denom)

                metadata = dict(point.payload)
                if "content" in metadata:
                    del metadata["content"]
                metadatas.append(metadata)

                ids.append(point.id)

            has_more = (offset + num_points) < total_matching

            return {
                "documents": documents,
                "similarity_scores": similarity_scores,
                "metadatas": metadatas,
                "ids": ids,
                "offset": offset,
                "limit": n_results,
                "total_fetched": len(documents),
                "has_more": has_more,
                "total_matching": total_matching,
                "normalized_filters": normalized_filters,
                "status": status_for_hits(total_matching),
                "error": None,
            }
        except Exception as e:
            logger.error("Error in query_by_filter: %s", e, exc_info=True)
            return {
                "documents": [],
                "similarity_scores": [],
                "metadatas": [],
                "ids": [],
                "offset": offset,
                "limit": n_results,
                "total_fetched": 0,
                "has_more": False,
                "total_matching": 0,
                "normalized_filters": normalized_filters,
                "status": "error",
                "error": serialize_search_error(e),
            }

    def get_by_solr_id(self, solr_id: str) -> Optional[Dict[str, Any]]:
        try:
            result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="solr_id",
                            match=MatchValue(value=solr_id),
                        )
                    ]
                ),
                limit=1,
                with_payload=True,
                with_vectors=False,
            )

            points, _ = result

            if points:
                point = points[0]
                content = point.payload.get("content", "")
                metadata = dict(point.payload)
                if "content" in metadata:
                    del metadata["content"]

                return {
                    "id": str(point.id),
                    "document": content,
                    "metadata": metadata,
                }
            return None
        except Exception as e:
            logger.error("Error retrieving document by Solr ID: %s", e, exc_info=True)
            return None

    def _point_to_chunk_dict(self, point: Any) -> Dict[str, Any]:
        content = point.payload.get("content", "")
        metadata = dict(point.payload)
        if "content" in metadata:
            del metadata["content"]
        chunk_index = metadata.get("chunk_index", 0)
        return {
            "id": str(point.id),
            "document": content,
            "metadata": metadata,
            "chunk_index": chunk_index,
        }

    def get_chunks_by_parent_id(self, parent_doc_id: str) -> List[Dict[str, Any]]:
        try:
            chunks: List[Dict[str, Any]] = []
            page_size = self._chunks_page_size
            scroll_filter = Filter(
                must=[
                    FieldCondition(
                        key="parent_doc_id",
                        match=MatchValue(value=parent_doc_id),
                    )
                ]
            )

            next_offset = None
            while True:
                points, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=scroll_filter,
                    limit=page_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in points:
                    chunks.append(self._point_to_chunk_dict(point))

                if next_offset is None:
                    break

            chunks.sort(key=lambda x: x["chunk_index"])
            return chunks
        except Exception as e:
            logger.error(
                "Error retrieving chunks by parent ID %s: %s",
                parent_doc_id,
                e,
                exc_info=True,
            )
            return []

    def get_chunks_by_parent_ids(
        self,
        parent_doc_ids: List[str],
        chunks_per_parent: Optional[int] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        unique_parents = list(dict.fromkeys(pid for pid in parent_doc_ids if pid))
        if not unique_parents:
            return {}

        try:
            scroll_filter = Filter(
                should=[
                    FieldCondition(
                        key="parent_doc_id",
                        match=MatchValue(value=pid),
                    )
                    for pid in unique_parents
                ]
            )
            page_size = self._chunks_page_size
            by_parent: Dict[str, List[Dict[str, Any]]] = {
                pid: [] for pid in unique_parents
            }

            next_offset = None
            while True:
                points, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=scroll_filter,
                    limit=page_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in points:
                    chunk = self._point_to_chunk_dict(point)
                    pid = chunk["metadata"].get("parent_doc_id")
                    if pid in by_parent:
                        by_parent[pid].append(chunk)

                if next_offset is None:
                    break

            for pid, chunks in by_parent.items():
                chunks.sort(key=lambda x: x["chunk_index"])
                if chunks_per_parent is not None:
                    by_parent[pid] = chunks[:chunks_per_parent]

            return {pid: chunks for pid, chunks in by_parent.items() if chunks}
        except Exception as e:
            logger.error(
                "Error batch-retrieving chunks for %d parents: %s",
                len(unique_parents),
                e,
                exc_info=True,
            )
            return {}

    def delete_by_parent_id(self, parent_doc_id: str) -> bool:
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="parent_doc_id",
                            match=MatchValue(value=parent_doc_id),
                        )
                    ]
                ),
            )
            logger.debug("Deleted all chunks for parent %s", parent_doc_id)
            return True
        except Exception as e:
            logger.error(
                "Error deleting chunks for parent %s: %s",
                parent_doc_id,
                e,
                exc_info=True,
            )
            return False

    def count_with_filter(
        self, metadata_filters: Optional[Dict[str, Any]] = None
    ) -> int:
        try:
            qdrant_filter = None
            if metadata_filters:
                qdrant_filter = self._build_qdrant_filter(metadata_filters)

            count_result = self.client.count(
                collection_name=self.collection_name,
                count_filter=qdrant_filter,
                exact=True,
            )
            return int(count_result.count)
        except Exception as e:
            logger.error("Error counting with filter: %s", e, exc_info=True)
            return 0

    def count_parents_with_filter(
        self, metadata_filters: Optional[Dict[str, Any]] = None
    ) -> int:
        try:
            qdrant_filter = None
            if metadata_filters:
                qdrant_filter = self._build_qdrant_filter(metadata_filters)
            if not qdrant_filter:
                return 0

            seen: set = set()
            next_offset = None
            while True:
                points, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=qdrant_filter,
                    limit=self._chunks_page_size,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in points:
                    payload = point.payload or {}
                    pid = payload.get("parent_doc_id")
                    if not pid:
                        solr_id = str(payload.get("solr_id", ""))
                        if "-chunk" in solr_id:
                            pid = solr_id.rsplit("-chunk", 1)[0]
                        elif solr_id:
                            pid = solr_id
                    if pid:
                        seen.add(str(pid))
                if next_offset is None:
                    break
            return len(seen)
        except Exception as e:
            logger.error("Error counting parents with filter: %s", e, exc_info=True)
            return 0

    def get_count(self) -> int:
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return collection_info.points_count
        except Exception as e:
            logger.error("Error getting count: %s", e, exc_info=True)
            return 0

    def get_parent_count(self) -> Optional[int]:
        try:
            seen: set = set()
            next_offset = None
            page_size = self._chunks_page_size
            while True:
                points, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=page_size,
                    offset=next_offset,
                    with_payload=["parent_doc_id"],
                    with_vectors=False,
                )
                for p in points:
                    pid = (p.payload or {}).get("parent_doc_id")
                    if pid:
                        seen.add(pid)
                if next_offset is None:
                    break
            return len(seen)
        except Exception as e:
            logger.warning("Could not compute parent count: %s", e)
            return None

    def status(self) -> dict:
        info: dict = {
            "collection": self.collection_name,
            "vector_size": self.vector_size,
            "points_count": 0,
            "parent_count": None,
        }
        try:
            collection_info = self.client.get_collection(self.collection_name)
            info["vector_size"] = collection_info.config.params.vectors.size
            info["points_count"] = collection_info.points_count
        except Exception as e:
            logger.debug("Could not introspect Qdrant collection: %s", e)
        info["parent_count"] = self.get_parent_count()
        return info

    def clear_collection(self) -> bool:
        try:
            try:
                self.client.delete_collection(collection_name=self.collection_name)
            except Exception as e:
                logger.warning("Error deleting collection (will reset state anyway): %s", e)

            self.vector_size = None
            logger.info("Cleared vector database collection")
            return True
        except Exception as e:
            logger.error("Error clearing collection: %s", e, exc_info=True)
            return False
