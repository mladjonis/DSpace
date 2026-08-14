import logging
import re
from typing import Any, Dict, List, Optional
import pysolr
import requests
from config import AppConfig, FieldsConfig
from services.filter_normalization import (
    DATE_FILTER_FIELDS,
    normalize_metadata_filters,
)
from services.search_contract import serialize_search_error, status_for_hits

logger = logging.getLogger(__name__)
ITEM_QUERY = "search.resourcetype:Item"


class SolrService:
    def __init__(self, config: AppConfig, fields: FieldsConfig) -> None:
        self._config = config
        self._fields = fields

        self.solr_url = config.storage.solr_url
        self.get_all_fields_path = config.storage.solr_get_all_fields_path
        self.search_collection = config.storage.solr_collection
        self._last_modified_field = config.storage.solr_last_modified_field

        self.meta_data_fields = list(fields.metadata_fields)
        self.field_semantic_mapping = dict(fields.semantic_mapping)

        solr_collection_url = f"{self.solr_url.rstrip('/')}/{self.search_collection}"
        self.solr = pysolr.Solr(solr_collection_url, always_commit=True, timeout=10)
        self._field_list_cache: Optional[List[str]] = None

    def get_all_field_names(self) -> List[str]:
        if self._field_list_cache is not None:
            return self._field_list_cache
        
        fields_url = f"{self.solr_url.rstrip('/')}/{self.search_collection}/{self.get_all_fields_path.rstrip('/')}"
        response = requests.get(fields_url)
        response.raise_for_status()
        
        fields_data = response.json()

        field_names = []
        
        fields = (fields_data or {}).get("fields", {})

        for field_name, field_info in fields.items():
            field_names.append(field_name)
        
        self._field_list_cache = field_names
        return self._field_list_cache
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:     
        try:
            results = self.solr.search(f'search.resourceid:{doc_id}')
            if results.docs:
                return results.docs[0]
            return None
        except Exception as e:
            logger.error("Error retrieving document %s: %s", doc_id, e, exc_info=True)
            return None
    
    def get_all_documents(self, batch_size: int = 100, max_docs: Optional[int] = None) -> List[Dict[str, Any]]:
        documents = []
        start = 0
        
        try:
            while True:
                results = self.solr.search('*:*', rows=batch_size, start=start)
                
                if not results.docs:
                    break
                
                documents.extend(results.docs)
                
                if max_docs and len(documents) >= max_docs:
                    documents = documents[:max_docs]
                    break
                
                if len(results.docs) < batch_size:
                    break
                
                start += batch_size
            
            return documents
        except Exception as e:
            logger.error("Error retrieving documents: %s", e, exc_info=True)
            return documents
    
    def extract_combined_content(self, document: Dict[str, Any]) -> str:
        # all text fields as a single string
        text_fields = self.get_all_field_names()
        text_parts = []
        
        for field in text_fields:
            if field in document:
                value = document[field]
                if isinstance(value, list):
                    text_parts.extend([str(v) for v in value if v])
                else:
                    if value:
                        text_parts.append(str(value))
        
        return " ".join(text_parts)
    
    def extract_by_field_list(self, document: Dict[str, Any], field_list: List[str]) -> Dict[str, Any]:        
        # semantic field mapping (from config) to add context to field values
        extracted = {
            'fields': {},
            'combined_content': ''
        }
        
        content_parts = []
        
        for field_name in field_list:
            field_name = field_name.strip()
            
            if field_name in document:
                value = document[field_name]
                
                semantic_label = self.field_semantic_mapping.get(field_name, field_name)
                
                if isinstance(value, list):
                    filtered_values = [str(v) for v in value if v]
                    if filtered_values:
                        extracted['fields'][field_name] = filtered_values
                        
                        combined_value = " ".join(filtered_values)
                        semantic_content = f"{semantic_label}: {combined_value}"
                        content_parts.append(semantic_content)
                else:
                    if value:
                        extracted['fields'][field_name] = str(value)
                        
                        semantic_content = f"{semantic_label}: {str(value)}"
                        content_parts.append(semantic_content)
        
        extracted['combined_content'] = "\n".join(content_parts)
        
        return extracted
    
    def get_document_metadata(self, document: Dict[str, Any]) -> Dict[str, Any]:
        metadata = {}
        
        for field_name in self.meta_data_fields:
            field_name = field_name.strip()
            if field_name in document:
                value = document[field_name]
                if value:
                    metadata[field_name] = value
        
        return metadata
    
    def keyword_search(
        self,
        query: str,
        num_results: int = 30,
        query_fields: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        normalized_filters: Dict[str, Any] = {}
        fq_clauses: List[str] = [ITEM_QUERY]
        try:
            normalized_filters = normalize_metadata_filters(metadata_filters)
            search_params: Dict[str, Any] = {
                'rows': num_results,
                'fl': 'search.uniqueid,search.resourceid,score',
            }

            if query_fields:
                search_params['defType'] = 'edismax'
                search_params['qf'] = query_fields
                search_params['q.op'] = 'OR'
                search_params['sow'] = 'true'
                search_params['mm'] = self._compute_edismax_mm(query)
                search_params['sort'] = 'score desc,search.uniqueid asc'

            fq_clauses.extend(self._build_solr_fq(normalized_filters))
            search_params['fq'] = fq_clauses
            logger.debug("Solr fq clauses: %s", fq_clauses)

            results = self.solr.search(query, **search_params)

            bm25_results: List[Dict[str, Any]] = []
            for doc in results.docs:
                doc_id = str(doc.get('search.uniqueid', ''))
                score = float(doc.get('score', 0.0))
                if doc_id:
                    bm25_results.append({
                        'doc_id': doc_id,
                        'score': score,
                    })

            num_found = getattr(results, 'hits', len(bm25_results))

            logger.info(
                "BM25 keyword search returned %d results (num_found=%s)",
                len(bm25_results),
                num_found,
            )
            return {
                'results': bm25_results,
                'num_found': int(num_found) if num_found is not None else len(bm25_results),
                'fq': fq_clauses,
                'normalized_filters': normalized_filters,
                'status': status_for_hits(
                    int(num_found) if num_found is not None else len(bm25_results)
                ),
                'error': None,
            }
        except Exception as e:
            logger.error("Error performing BM25 keyword search: %s", e, exc_info=True)
            return {
                'results': [],
                'num_found': 0,
                'fq': fq_clauses,
                'normalized_filters': normalized_filters,
                'status': 'error',
                'error': serialize_search_error(e),
            }

    _UNSAFE_CHARS = re.compile(r'(["\\])')

    @classmethod
    def _escape_solr_value(cls, value: str) -> str:
        return cls._UNSAFE_CHARS.sub(r'\\\1', value)

    @classmethod
    def _count_edismax_terms(cls, query: str) -> int:
        return len(
            [term for term in re.split(r"[\s\-]+", query.strip()) if len(term) >= 2]
        )

    @classmethod
    def _compute_edismax_mm(cls, query: str) -> str:
        term_count = cls._count_edismax_terms(query)
        if term_count <= 1:
            return "1"
        if term_count == 2:
            return "2"
        return str(term_count - 1)

    @classmethod
    def _format_date_bound(cls, value: str, *, upper: bool) -> str:
        value = str(value).strip()
        if re.match(r'^\d{4}$', value):
            return (
                f"{value}-12-31T23:59:59.999999Z"
                if upper
                else f"{value}-01-01T00:00:00Z"
            )
        return value

    _PERSON_NAME_FIELDS = frozenset({"author", "dc.contributor"})

    @classmethod
    def _person_name_tokens(cls, name: str) -> List[str]:
        raw = cls._escape_solr_value(str(name).strip())
        return [t for t in re.split(r"[\s,]+", raw) if len(t) >= 2]

    @classmethod
    def _build_person_name_fq(cls, field: str, name: str) -> Optional[str]:
        tokens = cls._person_name_tokens(name)
        if not tokens:
            return None
        if len(tokens) == 1:
            return f"{field}:{tokens[0]}"
        return f"{field}:({' AND '.join(tokens)})"

    @classmethod
    def _build_field_fq(cls, field: str, value: Any) -> Optional[str]:
        if isinstance(value, list):
            clauses = [
                cls._build_person_name_fq(field, str(v))
                if field in cls._PERSON_NAME_FIELDS
                else f'{field}:"{cls._escape_solr_value(str(v).strip())}"'
                for v in value
                if str(v).strip()
            ]
            clauses = [c for c in clauses if c]
            if not clauses:
                return None
            return f"({' OR '.join(clauses)})"

        safe_val = cls._escape_solr_value(str(value).strip())
        if not safe_val:
            return None
        if field in cls._PERSON_NAME_FIELDS:
            return cls._build_person_name_fq(field, safe_val)
        return f'{field}:"{safe_val}"'

    @classmethod
    def _build_solr_fq(cls, metadata_filters: Dict[str, Any]) -> List[str]:
        fq: List[str] = []
        if not metadata_filters:
            return fq

        normalized_filters = normalize_metadata_filters(metadata_filters)
        for field, value in normalized_filters.items():
            if value is None or value == "":
                continue

            if field in DATE_FILTER_FIELDS and isinstance(value, list):
                alternatives: List[str] = []
                for item in value:
                    if isinstance(item, dict) and ("from" in item or "to" in item):
                        from_val = str(item.get("from") or "*")
                        to_val = str(item.get("to") or "*")
                        alternatives.append(f"{field}:[{from_val} TO {to_val}]")
                    elif item not in (None, ""):
                        safe_val = cls._escape_solr_value(str(item).strip())
                        if safe_val:
                            alternatives.append(f'{field}:"{safe_val}"')
                if alternatives:
                    fq.append(f"({' OR '.join(alternatives)})")
                continue

            if isinstance(value, dict) and ("from" in value or "to" in value):
                from_val = (
                    cls._format_date_bound(str(value["from"]), upper=False)
                    if value.get("from")
                    else "*"
                )
                to_val = (
                    cls._format_date_bound(str(value["to"]), upper=True)
                    if value.get("to")
                    else "*"
                )
                fq.append(f"{field}:[{from_val} TO {to_val}]")
                continue

            clause = cls._build_field_fq(field, value)
            if clause:
                fq.append(clause)

        return fq

    def get_document_id(self, document: Dict[str, Any]) -> Optional[str]:
        return str(document['search.uniqueid'])

    def get_documents_modified_since(
        self,
        since: str,
        max_docs: Optional[int] = None,
        batch_size: int = 100,
    ) -> List[Dict[str, Any]]:
        field = self._last_modified_field
        start_val = str(since).strip()
        if not start_val:
            logger.warning("get_documents_modified_since called with empty since")
            return []
        if len(start_val) == 4 and start_val.isdigit():
            start_val = f"{start_val}-01-01T00:00:00Z"

        query = f"{field}:[{start_val} TO NOW]"
        documents: List[Dict[str, Any]] = []
        start = 0
        try:
            while True:
                results = self.solr.search(query, rows=batch_size, start=start)
                if not results.docs:
                    break
                documents.extend(results.docs)
                if max_docs and len(documents) >= max_docs:
                    documents = documents[:max_docs]
                    break
                if len(results.docs) < batch_size:
                    break
                start += batch_size
            logger.info(
                "Delta Solr query '%s' returned %d document(s)", query, len(documents)
            )
            return documents
        except Exception as e:
            logger.error("Error running delta Solr query: %s", e, exc_info=True)
            return documents
