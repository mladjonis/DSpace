import json
import logging
from typing import Any, Dict, Optional
from config import AppConfig, FieldsConfig
from services.cache_service import CacheService
from services.openai_service import OpenAIService

logger = logging.getLogger(__name__)


class QueryAnalysisService:
    def __init__(
        self,
        config: AppConfig,
        fields: FieldsConfig,
        openai_service: OpenAIService,
        cache_service: Optional[CacheService] = None,
    ) -> None:
        self._config = config
        self._fields = fields
        self.openai_service = openai_service
        self.cache_service = cache_service

        self.available_metadata_fields = list(fields.metadata_fields)
        self.field_semantic_mapping = dict(fields.semantic_mapping)
        self.field_descriptions = dict(fields.field_descriptions)

        self.metadata_schema = self._build_metadata_schema()

    def _build_metadata_schema(self) -> str:
        lines = ["Available metadata fields for filtering:"]
        for field in self.available_metadata_fields:
            label = self.field_semantic_mapping.get(field, field)
            desc = self.field_descriptions.get(field, "")
            suffix = f": {desc}" if desc else ""
            lines.append(f"- {field} ({label}){suffix}")
        return "\n".join(lines)
    
    def analyze_query(self, user_query: str) -> Dict[str, Any]:
        model_tag = f"qa-{self._config.llm.openai_query_analysis_model}"
        if self.cache_service:
            cached = self.cache_service.get_query_analysis(user_query, model_tag=model_tag)
            if cached is not None:
                logger.debug("Query analysis cache hit for: %s...", user_query[:50])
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
- Only filter terms, no topic: Set semantic_query="" and use_semantic_ranking=false. This
  INCLUDES queries that are only an author, publisher, and/or date with no subject — the
  bare nouns "papers"/"articles"/"documents"/"works" are NOT a topic. e.g. "papers written
  by Eve Marder", "articles by Smith", "papers published by Elsevier", "by Smith 2023" all
  -> semantic_query="", use_semantic_ranking=false. Only keep a semantic_query when a real
  subject remains after removing the filter and the scaffolding (e.g. "dengue papers by X").
- Multiple values for same field: Use array format {{"author": ["Smith", "Jones"]}}
- Uncertain filters: DO NOT include them, keep in semantic_query instead

SEMANTIC QUERY (TOPIC) DISTILLATION:
- semantic_query must contain ONLY the distinctive topical concept being searched for -
  the words that actually narrow down WHICH documents match.
- Strip conversational scaffolding and request phrasing: "find me", "show me", "can you",
  "I want", "I am looking for", "tell me about", "that mention", "related to", etc.
- Strip words that virtually every item in a document repository would trivially match,
  because they carry no discriminating signal: e.g. "paper", "papers", "document",
  "documents", "article", "publication", "publications", "research", "study", "item(s)".
- KEEP named entities, distinctive nouns, exact titles, and quoted phrases intact.
- If, after stripping the above, NOTHING distinctive remains (the query was only
  scaffolding and/or filters), set semantic_query="" and use_semantic_ranking=false so
  the search relies on the filters alone.
- If a dc.title filter is present (especially from a multi-turn rewrite that quoted
  the full title), do NOT use vague filler as semantic_query ("more information",
  "details", "tell me about", "information about"). Set semantic_query="" and
  use_semantic_ranking=false — the title filter already identifies the document.
- If there are NO filters AND no distinctive topic remains, keep the original query as
  semantic_query (do not return empty).
- Examples of distillation:
  * "find me papers that mention Video-Based Solution" -> "Video-Based Solution"
  * "show me research papers about machine learning" -> "machine learning"
  * "tell me more about the Tax Time coaching study" -> "Tax Time coaching"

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
Q: "find me papers that mention Video-Based Solution"
A: {{"has_filters": false, "filters": {{}}, "semantic_query": "Video-Based Solution", "use_semantic_ranking": true, "confidence": 0.9}}

Q: "machine learning papers by John Smith from 2023"
A: {{"has_filters": true, "filters": {{"author": "John Smith", "dc.date.issued_dt": "2023"}}, "semantic_query": "machine learning", "use_semantic_ranking": true, "confidence": 0.95}}

Q: "recent neural network research"
A: {{"has_filters": true, "filters": {{"dc.date.issued_dt": {{"from": "2019", "to": "2022"}}}}, "semantic_query": "neural network", "use_semantic_ranking": true, "confidence": 0.8}}

Q: "what is quantum computing"
A: {{"has_filters": false, "filters": {{}}, "semantic_query": "quantum computing", "use_semantic_ranking": true, "confidence": 0.9}}

Q: "theses about climate change from MIT published between 2018 and 2022"
A: {{"has_filters": true, "filters": {{"dc.type": "thesis", "dc.publisher": "MIT", "dc.date.issued_dt": {{"from": "2018", "to": "2022"}}}}, "semantic_query": "climate change", "use_semantic_ranking": true, "confidence": 0.9}}

Q: "Smith 2020"
A: {{"has_filters": true, "filters": {{"author": "Smith", "dc.date.issued_dt": "2020"}}, "semantic_query": "", "use_semantic_ranking": false, "confidence": 0.85}}

Q: "papers about machine learning by Smith"
A: {{"has_filters": true, "filters": {{"author": "Smith"}}, "semantic_query": "machine learning", "use_semantic_ranking": true, "confidence": 0.9}}

Q: "find me documents that are issued in 2016 and 2017"
A: {{"has_filters": true, "filters": {{"dc.date.issued_dt": ["2016", "2017"]}}, "semantic_query": "", "use_semantic_ranking": false, "confidence": 0.9}}

Q: "research papers from 2019, 2020 or 2021"
A: {{"has_filters": true, "filters": {{"dc.date.issued_dt": ["2019", "2020", "2021"]}}, "semantic_query": "", "use_semantic_ranking": false, "confidence": 0.9}}

Q: "more information about the paper 'Promoting Savings at Tax Time through a Video-Based Solution-Focused Brief Coaching Intervention' by Lance Palmer"
A: {{"has_filters": true, "filters": {{"dc.title": "Promoting Savings at Tax Time through a Video-Based Solution-Focused Brief Coaching Intervention", "author": "Lance Palmer"}}, "semantic_query": "", "use_semantic_ranking": false, "confidence": 0.95}}

Q: "papers written by Eve Marder"
A: {{"has_filters": true, "filters": {{"author": "Eve Marder"}}, "semantic_query": "", "use_semantic_ranking": false, "confidence": 0.95}}

Q: "articles by Anna Guinot"
A: {{"has_filters": true, "filters": {{"author": "Anna Guinot"}}, "semantic_query": "", "use_semantic_ranking": false, "confidence": 0.95}}

Q: "papers by Stig Bojesen from 2016"
A: {{"has_filters": true, "filters": {{"author": "Stig Bojesen", "dc.date.issued_dt": "2016"}}, "semantic_query": "", "use_semantic_ranking": false, "confidence": 0.95}}

Q: "papers published by Nature Publishing Group"
A: {{"has_filters": true, "filters": {{"dc.publisher": "Nature Publishing Group"}}, "semantic_query": "", "use_semantic_ranking": false, "confidence": 0.9}}

Q: "dengue papers by Cameron Simmons"
A: {{"has_filters": true, "filters": {{"author": "Cameron Simmons"}}, "semantic_query": "dengue", "use_semantic_ranking": true, "confidence": 0.95}}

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
                model=self._config.llm.openai_query_analysis_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,  # TODO: check if temperature needs to be higher (test it)
                response_format={"type": "json_object"},
            )
            
            result = json.loads(response.choices[0].message.content)
            
            validated = self._validate_and_normalize_result(result, user_query)

            if self.cache_service:
                self.cache_service.set_query_analysis(
                    user_query, validated, model_tag=model_tag
                )

            return validated
            
        except Exception as e:
            logger.error("Error analyzing query: %s", e, exc_info=True)
            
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
        
        #TODO: check this: low confidence should disable filters (fallback rule)
        if result['confidence'] < 0.6:
            logger.warning(
                "Low query-analysis confidence (%s); disabling filters as fallback",
                result['confidence'],
            )
            result['filters'] = {}
            result['has_filters'] = False
            result['semantic_query'] = original_query
            return result
        
        valid_filters = {}
        for field, value in result['filters'].items():
            if field not in self.available_metadata_fields:
                logger.warning("Ignoring filter for unknown field: %s", field)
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

        if not result.get('use_semantic_ranking') and result.get('has_filters'):
            result['semantic_query'] = ''
        
        return result
    