import pysolr
import requests
from typing import Dict, List, Any, Optional
from config import Config

class SolrService:
    def __init__(self):
        self.solr_url = Config.SOLR_URL
        self.get_all_fields_path = Config.SOLR_GET_ALL_FIELDS_PATH
        self.search_collection = Config.SOLR_COLLECTION
        self.meta_data_fields = Config.META_DATA_FIELD_LIST
        self.field_semantic_mapping = Config.FIELD_SEMANTIC_MAPPING
        solr_collection_url = f"{self.solr_url.rstrip('/')}/{self.search_collection}"
        self.solr = pysolr.Solr(solr_collection_url, always_commit=True, timeout=10)
        self._field_list_cache = None
    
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
            print(f"Error retrieving document {doc_id}: {e}")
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
            print(f"Error retrieving documents: {e}")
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
    
    def keyword_search(self, query: str, num_results: int = 30, query_fields: Optional[str] = None) -> List[Dict[str, Any]]:
        try:
            search_params = {
                'rows': num_results,
                'fl': 'search.uniqueid,search.resourceid,score',
            }
            
            if query_fields:
                search_params['defType'] = 'edismax'
                search_params['qf'] = query_fields
            
            results = self.solr.search(query, **search_params)
            
            bm25_results = []
            for doc in results.docs:
                doc_id = str(doc.get('search.uniqueid', ''))
                score = float(doc.get('score', 0.0))
                if doc_id:
                    bm25_results.append({
                        'doc_id': doc_id,
                        'score': score
                    })
            
            print(f"BM25 keyword search returned {len(bm25_results)} results")
            return bm25_results
        except Exception as e:
            print(f"Error performing BM25 keyword search: {e}")
            return []
    
    def get_document_id(self, document: Dict[str, Any]) -> Optional[str]:
        return str(document['search.uniqueid'])
