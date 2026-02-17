import json
from typing import Dict, Any, List, Optional
from services.openai_service import OpenAIService
from config import Config


class QueryAnalysisService:
    def __init__(self, cache_service=None):
        self.openai_service = OpenAIService()
        self.cache_service = cache_service
        self.available_metadata_fields = Config.META_DATA_FIELD_LIST
        self.field_semantic_mapping = Config.FIELD_SEMANTIC_MAPPING
        
        self.metadata_schema = self._build_metadata_schema()
    
    #TODO: refactor and improve to not use literals and multiple if, elif..
    def _build_metadata_schema(self) -> str:
        schema_parts = ["Available metadata fields for filtering:"]
        
        for field in self.available_metadata_fields:
            label = self.field_semantic_mapping.get(field, field)
            
            if field.startswith('dc.title'):
                schema_parts.append(f"- {field} ({label}): Document title")
            elif field.startswith('dc.description'):
                schema_parts.append(f"- {field} ({label}): Abstract or description")
            elif field.startswith('dc.subject'):
                schema_parts.append(f"- {field} ({label}): Keywords or subject terms")
            elif field.startswith('author'):
                schema_parts.append(f"- {field} ({label}): Authors or creators")
            elif field.startswith('dc.contributor'):
                schema_parts.append(f"- {field} ({label}): Contributors")
            elif field.startswith('dc.date'):
                schema_parts.append(f"- {field} ({label}): Date information")
            elif field.startswith('dc.type'):
                schema_parts.append(f"- {field} ({label}): Document type")
            elif field.startswith('dc.publisher'):
                schema_parts.append(f"- {field} ({label}): Publisher")
            else:
                schema_parts.append(f"- {field} ({label})")
        
        return "\n".join(schema_parts)
    
    def analyze_query(self, user_query: str) -> Dict[str, Any]:
        if self.cache_service:
            cached = self.cache_service.get_query_analysis(user_query)
            if cached is not None:
                print(f"Query analysis cache hit for: {user_query[:50]}...")
                return cached
        
        system_prompt = f"""You are a query analysis assistant for a document repository search system.
Your task is to analyze user queries and extract metadata filters.

{self.metadata_schema}

WHEN TO SET has_filters=false (DO NOT extract filters):
- Query is a general question: "what is X?", "explain Y", "how does Z work?"
- Query is just a topic/keyword: "machine learning", "climate change"
- Query uses "about", "on", "related to" WITHOUT explicit filter markers
- You are uncertain about any filter (confidence < 0.6)
- The query is very short (< 3 words) without clear filter markers

WHEN TO SET has_filters=true (DO extract filters):
- Explicit author mention: "by [name]", "author [name]", "[name] et al."
- Explicit date/year: "in 2023", "from 2020", "published 2019"
- Explicit institution: "from MIT", "by Harvard", "published by [org]"
- Explicit type: "thesis", "dissertation", "article", "report"

EDGE CASES:
- Empty or very short queries: Return has_filters=false, semantic_query=original query
- Only filter terms, no topic: Set semantic_query="documents" (e.g., "by Smith 2023" -> semantic_query="documents")
- Multiple values for same field: Use array format {{"author": ["Smith", "Jones"]}}
- Uncertain filters: DO NOT include them, keep in semantic_query instead

ENTITY DISAMBIGUATION RULES:
- Names (capitalized words after "by"/"author"): -> author
- Organizations/Universities after "from"/"published by": -> dc.publisher  
- Organizations mentioned as affiliations: -> dc.publisher (NOT author)
- Years (4 digits) after "in"/"from"/"published": -> dc.date.issued_dt
- Keywords in quotes or after "tagged"/"subject"/"category": -> dc.subject
- Keywords after "about"/"on"/"related to": -> semantic_query (NOT dc.subject)

BOOLEAN OPERATORS:
- "AND" between different fields: Both filters apply (default behavior)
- "OR" for same field: {{"author": ["Smith", "Jones"]}} (either author)
- "papers by Smith or Jones" -> {{"author": ["Smith", "Jones"]}}
- "papers by Smith and about AI" -> {{"author": "Smith"}}, semantic_query: "AI"

DATE FILTERING:
- Multiple discrete years: Use array format {{"dc.date.issued_dt": ["2016", "2017"]}}
- Date range (continuous): Use object format {{"dc.date.issued_dt": {{"from": "2018", "to": "2022"}}}}
- "in 2016 and 2017" or "from 2016 or 2017" -> {{"dc.date.issued_dt": ["2016", "2017"]}}
- "between 2018 and 2022" or "from 2018 to 2022" -> {{"dc.date.issued_dt": {{"from": "2018", "to": "2022"}}}}

EXAMPLES:
Q: "machine learning papers by John Smith from 2023"
A: {{"has_filters": true, "filters": {{"author": "John Smith", "dc.date.issued_dt": "2023"}}, "semantic_query": "machine learning papers", "confidence": 0.95}}

Q: "recent neural network research"
A: {{"has_filters": true, "filters": {{"dc.date.issued_dt": {{"from": "2019", "to": "2022"}}}}, "semantic_query": "neural network research", "confidence": 0.8}}

Q: "what is quantum computing"
A: {{"has_filters": false, "filters": {{}}, "semantic_query": "quantum computing", "confidence": 0.9}}

Q: "theses about climate change from MIT published between 2018 and 2022"
A: {{"has_filters": true, "filters": {{"dc.type": "thesis", "dc.publisher": "MIT", "dc.date.issued_dt": {{"from": "2018", "to": "2022"}}}}, "semantic_query": "climate change", "confidence": 0.9}}

Q: "Smith 2020"
A: {{"has_filters": true, "filters": {{"author": "Smith", "dc.date.issued_dt": "2020"}}, "semantic_query": "documents", "use_semantic_ranking": false, "confidence": 0.85}}

Q: "papers about machine learning by Smith"
A: {{"has_filters": true, "filters": {{"author": "Smith"}}, "semantic_query": "machine learning", "use_semantic_ranking": true, "confidence": 0.9}}

Q: "find me documents that are issued in 2016 and 2017"
A: {{"has_filters": true, "filters": {{"dc.date.issued_dt": ["2016", "2017"]}}, "semantic_query": "documents", "use_semantic_ranking": false, "confidence": 0.9}}

Q: "research papers from 2019, 2020 or 2021"
A: {{"has_filters": true, "filters": {{"dc.date.issued_dt": ["2019", "2020", "2021"]}}, "semantic_query": "research papers", "use_semantic_ranking": true, "confidence": 0.9}}

OUTPUT FORMAT (JSON only):
{{
    "has_filters": boolean,
    "filters": {{"field": "value" or ["value1", "value2"] or {{"from": "start", "to": "end"}} for date ranges}},
    "semantic_query": "topic without filter terms",
    "use_semantic_ranking": boolean (false if semantic_query is generic like "documents"/"papers"/"items", true if it contains a meaningful topic),
    "confidence": 0.0 to 1.0
}}"""

        user_prompt = f"Analyze this query: {user_query}"
        
        if not user_query or not user_query.strip():
            return {
                'has_filters': False,
                'filters': {},
                'semantic_query': '',
                'confidence': 1.0,
                'edge_case': 'empty_query'
            }
        
        try:
            response = self.openai_service.client.chat.completions.create(
                model=Config.OPENAI_QUERY_ANALYSIS_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,  #TODO: check if temperature needs to be higher (test it)
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            
            validated = self._validate_and_normalize_result(result, user_query)
            
            if self.cache_service:
                self.cache_service.set_query_analysis(user_query, validated)
            
            return validated
            
        except Exception as e:
            print(f"Error analyzing query: {e}")
            import traceback
            traceback.print_exc()
            
            return {
                'has_filters': False,
                'filters': {},
                'semantic_query': user_query,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _validate_and_normalize_result(self, result: Dict[str, Any], original_query: str) -> Dict[str, Any]:
        if 'has_filters' not in result:
            result['has_filters'] = False
        
        if 'filters' not in result:
            result['filters'] = {}
        
        if 'semantic_query' not in result:
            result['semantic_query'] = original_query
        
        if 'confidence' not in result:
            result['confidence'] = 0.5
        
        if 'use_semantic_ranking' not in result:
            semantic_lower = result.get('semantic_query', '').lower().strip()
            has_filters = bool(result.get("filters"))
            result['use_semantic_ranking'] = has_filters or (len(semantic_lower) > 3 and not semantic_lower.isspace())
        
        try:
            result['confidence'] = max(0.0, min(1.0, float(result['confidence'])))
        except (ValueError, TypeError):
            result['confidence'] = 0.5
        
        if not result['semantic_query'] or result['semantic_query'].strip() == '':
            result['semantic_query'] = original_query
        
        # low confidence should disable filters (fallback rule)
        if result['confidence'] < 0.6:
            print(f"Warning: Low confidence ({result['confidence']}), disabling filters as fallback")
            result['filters'] = {}
            result['has_filters'] = False
            result['semantic_query'] = original_query
            return result
        
        valid_filters = {}
        for field, value in result['filters'].items():
            if field not in self.available_metadata_fields:
                print(f"Warning: Ignoring filter for unknown field: {field}")
                continue
            
            if isinstance(value, dict) and ('from' in value or 'to' in value):
                range_filter = {}
                if 'from' in value and value['from']:
                    range_filter['from'] = str(value['from']).strip()
                if 'to' in value and value['to']:
                    range_filter['to'] = str(value['to']).strip()
                if range_filter:
                    valid_filters[field] = range_filter
            elif isinstance(value, list):
                cleaned_values = [str(v).strip() for v in value if v and str(v).strip()]
                if cleaned_values:
                    valid_filters[field] = cleaned_values
            elif value and str(value).strip():
                valid_filters[field] = str(value).strip()
        
        result['filters'] = valid_filters
        
        if not result['filters']:
            result['has_filters'] = False
        
        return result
    