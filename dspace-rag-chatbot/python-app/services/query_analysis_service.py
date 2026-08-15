import hashlib
import json
import logging
import math
from collections.abc import Mapping
from typing import Any, Dict, Optional

from config import AppConfig, FieldsConfig
from config.search_modes import (
    SEARCH_MODE_SEMANTIC,
    SEARCH_MODE_TITLE_LOOKUP,
    VALID_SEARCH_MODES,
)
from services.cache_service import CacheService
from services.filter_normalization import DATE_FILTER_FIELDS
from services.openai_service import OpenAIService


logger = logging.getLogger(__name__)

_MIN_ANALYSIS_CONFIDENCE = 0.6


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

        self.query_analysis_filter_fields = list(
            fields.query_analysis_filter_fields
        )
        self.field_semantic_mapping = dict(fields.semantic_mapping)
        self.field_descriptions = dict(fields.field_descriptions)
        self.metadata_schema = self._build_metadata_schema()

    def _build_metadata_schema(self) -> str:
        lines = ["Allowed metadata filters:"]
        for field in self.query_analysis_filter_fields:
            description = self.field_descriptions.get(field, "")
            label = self.field_semantic_mapping.get(field, field)
            lines.append(f"- {field}: {description or label}")
        return "\n".join(lines)

    def _build_system_prompt(self) -> str:
        examples = [
            f"""Q: "Can you provide a summary of the key findings from the study on H5N1 influenza,
focusing on the methodology used and significant results related to viral load and
cytokine responses?"
A: {{"filters": {{}}, "retrieval_query": "H5N1 influenza viral load cytokine responses", "search_mode": "{SEARCH_MODE_SEMANTIC}", "confidence": 0.95}}""",
            f"""Q: "Find the paper titled ‘Influenza A H5N1 and HIV co-infection: case report’."
A: {{"filters": {{}}, "retrieval_query": "Influenza A H5N1 and HIV co-infection case report", "search_mode": "{SEARCH_MODE_TITLE_LOOKUP}", "confidence": 0.95}}""",
            f"""Q: "There was a review with ‘eye’ and ‘cytokine storm’ in the name—can you locate it?"
A: {{"filters": {{}}, "retrieval_query": "eye cytokine storm", "search_mode": "{SEARCH_MODE_TITLE_LOOKUP}", "confidence": 0.95}}""",
            f"""Q: "Influenza A H5N1 and HIV co-infection: case report"
A: {{"filters": {{}}, "retrieval_query": "Influenza A H5N1 and HIV co-infection case report", "search_mode": "{SEARCH_MODE_SEMANTIC}", "confidence": 0.95}}""",
        ]
        allowed_fields = set(self.query_analysis_filter_fields)
        if "author" in allowed_fields:
            examples.extend(
                [
                    f"""Q: "Tell me about What It’s Worth by Cherie Stueve."
A: {{"filters": {{"author": "Cherie Stueve"}}, "retrieval_query": "What It’s Worth", "search_mode": "{SEARCH_MODE_SEMANTIC}", "confidence": 0.95}}""",
                    f"""Q: "papers written by Eve Marder"
A: {{"filters": {{"author": "Eve Marder"}}, "retrieval_query": "", "search_mode": "{SEARCH_MODE_SEMANTIC}", "confidence": 0.95}}""",
                ]
            )
        if "dc.language" in allowed_fields:
            examples.append(
                f"""Language-intent contrast:
Q: "studies of Vietnamese children"
A: {{"filters": {{}}, "retrieval_query": "Vietnamese children", "search_mode": "{SEARCH_MODE_SEMANTIC}", "confidence": 0.95}}
Q: "dengue studies written in Vietnamese"
A: {{"filters": {{"dc.language": "Vietnamese"}}, "retrieval_query": "dengue", "search_mode": "{SEARCH_MODE_SEMANTIC}", "confidence": 0.95}}"""
            )
        examples_text = "\n\n".join(examples)

        return f"""Convert a user's document-repository request into metadata filters and a retrieval query.
Return JSON only. Keep retrieval_query in the user's language; do not translate its content.

{self.metadata_schema}

RULES:
1. Use only the allowed fields. Extract a filter only when the request explicitly
   constrains that metadata property. A term discussed by the documents is retrieval
   content, not a metadata filter.
2. Omit uncertain filters and retain their meaning in retrieval_query.
3. retrieval_query contains the substantive concepts that identify relevant documents.
   Remove only request framing, non-distinctive repository nouns, and constraints already
   represented by accepted filters. Preserve names, titles, quotations, identifiers,
   technical terms, and meaningful qualifiers.
4. Do not confuse subject matter, nationality, location, population, affiliation, study
   periods, or historical dates with document language, publisher, or publication date.
5. retrieval_query may be empty only when valid filters fully specify the request. If no
   valid filter or distinctive topic remains, use the original request as retrieval_query.
6. A scalar is one filter value. An array means OR alternatives for one field. Different
   fields combine with AND. Publication-date ranges use {{"from": "...", "to": "..."}}.
7. confidence is between 0 and 1. Use a value below 0.6 when the analysis is uncertain so
   the application can safely fall back to the original request.
8. Set search_mode to {SEARCH_MODE_TITLE_LOOKUP} only when the user explicitly constrains the supplied
   words or phrase to the document title or name. This includes incomplete remembered
   titles in any language. Keep the title words in retrieval_query; never emit a title
   metadata filter. A bare pasted title or a request about a topic uses {SEARCH_MODE_SEMANTIC}.

EXAMPLES:
{examples_text}

OUTPUT:
{{
    "filters": {{}},
    "retrieval_query": "substantive topic without accepted filter constraints",
    "search_mode": "{SEARCH_MODE_SEMANTIC}",
    "confidence": 0.95
}}"""

    def _cache_model_tag(self, system_prompt: str) -> str:
        prompt_fingerprint = hashlib.sha256(
            system_prompt.encode("utf-8")
        ).hexdigest()[:16]
        return (
            f"qa-{self._config.llm.openai_query_analysis_model}-"
            f"{prompt_fingerprint}"
        )

    @staticmethod
    def _fallback_result(
        original_query: str,
        *,
        confidence: float = 0.0,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        retrieval_query = original_query
        fallback: Dict[str, Any] = {
            "filters": {},
            "retrieval_query": retrieval_query,
            "search_mode": SEARCH_MODE_SEMANTIC,
            "confidence": confidence,
        }
        if error is not None:
            fallback["error"] = error
        return fallback

    def analyze_query(self, user_query: str) -> Dict[str, Any]:
        original_query = user_query if isinstance(user_query, str) else ""
        if not original_query.strip():
            return {
                "filters": {},
                "retrieval_query": "",
                "search_mode": SEARCH_MODE_SEMANTIC,
                "confidence": 1.0,
                "edge_case": "empty_query",
            }

        system_prompt = self._build_system_prompt()
        model_tag = self._cache_model_tag(system_prompt)
        if self.cache_service:
            cached = self.cache_service.get_query_analysis(
                original_query,
                model_tag=model_tag,
            )
            if cached is not None:
                logger.debug(
                    "Query analysis cache hit for: %s...",
                    original_query[:50],
                )
                return self._validate_and_normalize_result(
                    cached,
                    original_query,
                )

        try:
            response = self.openai_service.client.chat.completions.create(
                model=self._config.llm.openai_query_analysis_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": original_query},
                ],
                temperature=0.1,  # TODO: check if temperature needs to be higher (test it)
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            result = json.loads(response.choices[0].message.content)
            validated = self._validate_and_normalize_result(
                result,
                original_query,
            )

            if self.cache_service:
                self.cache_service.set_query_analysis(
                    original_query,
                    validated,
                    model_tag=model_tag,
                )
            return validated
        except Exception as exc:
            logger.error("Error analyzing query: %s", exc, exc_info=True)
            return self._fallback_result(original_query, error=str(exc))

    @staticmethod
    def _clean_filter_value(value: Any) -> Any:
        if isinstance(value, Mapping):
            cleaned_range = {
                bound: str(value[bound]).strip()
                for bound in ("from", "to")
                if value.get(bound) not in (None, "")
                and str(value[bound]).strip()
            }
            return cleaned_range or None

        if isinstance(value, list):
            cleaned_values = [
                str(item).strip()
                for item in value
                if item not in (None, "") and str(item).strip()
            ]
            return cleaned_values or None

        if value in (None, ""):
            return None
        cleaned_value = str(value).strip()
        return cleaned_value or None

    def _validate_and_normalize_result(
        self,
        result: Dict[str, Any],
        original_query: str,
    ) -> Dict[str, Any]:
        if not isinstance(result, Mapping):
            return self._fallback_result(original_query)

        try:
            raw_confidence = float(result.get("confidence", 0.5))
            if not math.isfinite(raw_confidence):
                raise ValueError("confidence must be finite")
            confidence = max(0.0, min(1.0, raw_confidence))
        except (TypeError, ValueError):
            confidence = 0.5

        if confidence < _MIN_ANALYSIS_CONFIDENCE:
            logger.warning(
                "Low query-analysis confidence (%s); using original query",
                confidence,
            )
            return self._fallback_result(
                original_query,
                confidence=confidence,
            )

        allowed_fields = set(self.query_analysis_filter_fields)
        raw_filters = result.get("filters", {})
        valid_filters: Dict[str, Any] = {}
        rejected_filter = False
        if isinstance(raw_filters, Mapping):
            for field, value in raw_filters.items():
                if field not in allowed_fields:
                    rejected_filter = True
                    logger.warning(
                        "Ignoring query-analysis filter for unconfigured field: %s",
                        field,
                    )
                    continue
                if isinstance(value, Mapping) and field not in DATE_FILTER_FIELDS:
                    rejected_filter = True
                    logger.warning(
                        "Ignoring range value for non-date filter field: %s",
                        field,
                    )
                    continue
                cleaned_value = self._clean_filter_value(value)
                if cleaned_value is not None:
                    valid_filters[field] = cleaned_value

        if "retrieval_query" not in result:
            return self._fallback_result(
                original_query,
                confidence=confidence,
            )

        raw_retrieval_query = result.get("retrieval_query")
        if not isinstance(raw_retrieval_query, str):
            return self._fallback_result(
                original_query,
                confidence=confidence,
            )
        retrieval_query = raw_retrieval_query.strip()

        raw_search_mode = result.get("search_mode", SEARCH_MODE_SEMANTIC)
        search_mode = (
            raw_search_mode
            if isinstance(raw_search_mode, str)
            and raw_search_mode in VALID_SEARCH_MODES
            else SEARCH_MODE_SEMANTIC
        )
        if raw_search_mode != search_mode:
            logger.warning(
                "Ignoring invalid query-analysis search mode: %r",
                raw_search_mode,
            )

        if rejected_filter and not valid_filters:
            retrieval_query = original_query
            search_mode = SEARCH_MODE_SEMANTIC
        elif rejected_filter and not retrieval_query:
            retrieval_query = original_query
            search_mode = SEARCH_MODE_SEMANTIC
        if search_mode == SEARCH_MODE_TITLE_LOOKUP and not retrieval_query:
            retrieval_query = original_query
            search_mode = SEARCH_MODE_SEMANTIC
        if not valid_filters and not retrieval_query:
            return self._fallback_result(
                original_query,
                confidence=confidence,
            )

        return {
            "filters": valid_filters,
            "retrieval_query": retrieval_query,
            "search_mode": search_mode,
            "confidence": confidence,
        }
