import logging
from typing import Any, Dict, List, Optional
import tiktoken
from openai import OpenAI, OpenAIError
from config import AppConfig
import json

logger = logging.getLogger(__name__)


class OpenAIService:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self.client = OpenAI(api_key=config.llm.openai_api_key)
        self.embedding_model = config.llm.openai_embedding_model
        self.chat_model = config.llm.openai_model
        self.temperature = config.llm.temperature

        try:
            self.encoding = tiktoken.encoding_for_model(self.chat_model)
        except Exception:
            self.encoding = tiktoken.get_encoding("cl100k_base")

        _DIMENSIONS = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        self.embedding_dimension = _DIMENSIONS.get(self.embedding_model)

    def cache_tag(self) -> str:
        dim = self.embedding_dimension or "unknown"
        return f"openai-{self.embedding_model}-{dim}"

    def embedding_info(self) -> dict:
        return {
            "source": "openai",
            "model": self.embedding_model,
            "dimension": self.embedding_dimension,
        }
    
    def create_embedding(self, text: str) -> Optional[List[float]]:
        try:
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=text
            )
            return response.data[0].embedding
        except OpenAIError as e:
            logger.error("OpenAI embedding request failed: %s", e, exc_info=True)
            return None
        except Exception as e:
            logger.error("Unexpected error creating embedding: %s", e, exc_info=True)
            return None
    
    def create_embeddings_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        embeddings: List[Optional[List[float]]] = []
        batch_size = 100

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                response = self.client.embeddings.create(
                    model=self.embedding_model,
                    input=batch
                )
                batch_embeddings = [item.embedding for item in response.data]
                embeddings.extend(batch_embeddings)
            except OpenAIError as e:
                logger.error("OpenAI batch embedding failed at offset %d: %s", i, e, exc_info=True)
                embeddings.extend([None] * len(batch))
            except Exception as e:
                logger.error("Unexpected error in batch embedding at offset %d: %s", i, e, exc_info=True)
                embeddings.extend([None] * len(batch))

        return embeddings
    
    def count_tokens(self, text: str) -> int:
        try:
            return len(self.encoding.encode(text))
        except Exception as e:
            logger.warning("Error counting tokens, falling back to char heuristic: %s", e)
            # rough estimate: 1 token ≈ 4 characters
            return len(text) // 4
    
    def truncate_text(self, text: str, max_tokens: int = 8000) -> str:
        try:
            tokens = self.encoding.encode(text)
            if len(tokens) <= max_tokens:
                return text
            
            truncated_tokens = tokens[:max_tokens]
            return self.encoding.decode(truncated_tokens)
        except Exception as e:
            logger.warning("Error truncating text, falling back to char slice: %s", e)
            chars_limit = max_tokens * 4
            return text[:chars_limit]
    
    def chat_completion(self,
                       messages: List[Dict[str, str]],
                       temperature: Optional[float] = None) -> Optional[str]:
        try:
            response = self.client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=temperature if temperature is not None else self.temperature
            )
            return response.choices[0].message.content
        except OpenAIError as e:
            logger.error("OpenAI chat completion failed: %s", e, exc_info=True)
            return None
        except Exception as e:
            logger.error("Unexpected error in chat completion: %s", e, exc_info=True)
            return None
    
    def build_rag_request(self,
                          query: str,
                          context_documents: List[Dict[str, Any]],
                          max_context_tokens: Optional[int] = None,
                          total_docs_found: Optional[int] = None) -> Dict[str, Any]:
        if max_context_tokens is None:
            max_context_tokens = self._config.llm.max_context_tokens

        min_remaining = self._config.indexing.min_remaining_context_tokens

        if total_docs_found is None:
            total_docs_found = len(context_documents)

        context_parts = []
        total_tokens = 0
        docs_included_in_context = 0
        
        for i, doc in enumerate(context_documents):
            doc_metadata = doc.get('metadata', {})
            
            doc_str = f"Document {i+1}:\n"
            
            title = (
                doc.get('title')
                or doc_metadata.get('dc.title')
                or doc_metadata.get('title')
            )
            if title:
                if isinstance(title, list):
                    title = " ".join(str(value) for value in title if value)
                doc_str += f"Title: {title}\n"
            if 'description' in doc:
                doc_str += f"Description: {doc['description']}\n"
            
            # add relevant metadata fields dynamically
            if doc_metadata:
                metadata_str = ""
                for key, value in doc_metadata.items():
                    # TODO: check if fields are indeed up to date
                    # skip already shown fields and internal fields
                    if key not in ['solr_id', 'title', 'dc.title', 'description', 'fulltext_preview',
                                  'chunk_index', 'total_chunks', 'parent_doc_id', 'is_first_chunk'] and value:
                        metadata_str += f"{key}: {value}\n"
                
                if metadata_str:
                    doc_str += f"Metadata:\n{metadata_str}\n"
            
            chunks = doc.get('chunks', None)
            
            if chunks and len(chunks) >= 1:
                # matched chunks > first chunk (if not already included) > remaining chunks in order
                
                matched_chunks = [c for c in chunks if c.get('is_matched', False)]
                unmatched_chunks = [c for c in chunks if not c.get('is_matched', False)]
                
                matched_chunks.sort(key=lambda x: x.get('similarity_score', 0.0), reverse=True)
                
                prioritized_chunks = []
                first_chunk = next((c for c in chunks if c.get('is_first_chunk', False)), None)
                first_chunk_included = False
                
                for chunk in matched_chunks:
                    prioritized_chunks.append(chunk)
                    if chunk.get('is_first_chunk', False):
                        first_chunk_included = True
                
                if first_chunk and not first_chunk_included:
                    prioritized_chunks.append(first_chunk)
                    first_chunk_included = True
                
                for chunk in unmatched_chunks:
                    if not (chunk.get('is_first_chunk', False) and first_chunk_included):
                        prioritized_chunks.append(chunk)
                
                doc_header_tokens = self.count_tokens(doc_str)
                content_prefix_tokens = self.count_tokens("Content: ")
                accumulated_content_tokens = 0
                chunk_contents = []
                
                total_chunks = len(chunks)
                
                for chunk in prioritized_chunks:
                    chunk_content = chunk.get('content', '')
                    if not chunk_content:
                        continue
                    
                    original_chunk_index = chunk.get('chunk_index', 0)
                    is_matched = chunk.get('is_matched', False)
                    
                    if total_chunks > 1:
                        match_indicator = " ★" if is_matched else ""
                        formatted_chunk = f"[Part {original_chunk_index + 1}/{total_chunks}{match_indicator}]\n{chunk_content}"
                    else:
                        formatted_chunk = chunk_content
                    
                    chunk_tokens = self.count_tokens(formatted_chunk)
                    separator_tokens = self.count_tokens('\n\n') if chunk_contents else 0
                    
                    total_doc_tokens = doc_header_tokens + content_prefix_tokens + accumulated_content_tokens + separator_tokens + chunk_tokens
                    
                    if total_tokens + total_doc_tokens > max_context_tokens:
                        remaining_tokens = max_context_tokens - total_tokens - doc_header_tokens - content_prefix_tokens - accumulated_content_tokens - separator_tokens
                        if remaining_tokens > min_remaining:
                            formatted_chunk = self.truncate_text(formatted_chunk, remaining_tokens)
                            chunk_contents.append(formatted_chunk)
                        break
                    
                    chunk_contents.append(formatted_chunk)
                    accumulated_content_tokens += chunk_tokens + separator_tokens
                
                separator = '\n\n'
                doc_str += f"Content: {separator.join(chunk_contents)}\n"
            else:
                doc_content = doc.get('content', doc.get('text', ''))
                doc_str += f"Content: {doc_content}\n"
            
            doc_tokens = self.count_tokens(doc_str)
            if total_tokens + doc_tokens > max_context_tokens:
                remaining_tokens = max_context_tokens - total_tokens
                if remaining_tokens > min_remaining:
                    doc_str = self.truncate_text(doc_str, remaining_tokens)
                    context_parts.append(doc_str)
                    docs_included_in_context += 1
                break
            
            context_parts.append(doc_str)
            total_tokens += doc_tokens
            docs_included_in_context += 1
        
        context = "\n\n".join(context_parts)

        base_system_prompt = (
            "You are a RAG (Retrieval-Augmented Generation) search assistant "
            "for a DSpace repository. Your primary purpose is to search and "
            "retrieve documents from the repository.\n\n"
            "SEARCH-FIRST BEHAVIOR:\n"
            "- Treat every input as a search query, not a conversation topic.\n"
            "- Always answer as if the user is searching for documents related to their query.\n"
            "- Do NOT provide dictionary definitions or general explanations; do NOT "
            "engage in general conversation unrelated to document search.\n\n"
            "RESPONSE GUIDELINES:\n"
            "1. For any query, summarize the relevant documents found in the context.\n"
            "2. Include key metadata: titles, authors, dates, and brief content summaries.\n"
            "3. Refer to sources by their titles, shortened only when necessary while "
            "remaining unambiguous; include the publication year when available. Never "
            "use internal labels such as 'Document 1' in the answer.\n"
            "4. Give a concise but substantive synthesis, usually 4-7 sentences, and "
            "focus on the retrieved documents.\n"
            "5. If the context is empty or nothing matches, say so plainly.\n"
            "6. The TOTAL number of matching documents is surfaced separately in the API "
            "response; you do not need to state it. If you choose to reference it, use the "
            "`total_docs_found` value provided below - never guess.\n"
        )

        structured_instructions = (
            "\nOUTPUT FORMAT:\n"
            "Return a JSON object with this exact shape (no markdown fences, "
            "no prose outside the JSON):\n"
            '{\n'
            '  "answer": "4-7 sentence natural-language synthesis referencing sources by title",\n'
            '  "citations": [\n'
            '    {"document_index": 1, "quote": "exact supporting passage from that source"},\n'
            '    ...\n'
            '  ],\n'
            '  "clarification_needed": null\n'
            '}\n'
            'Only cite documents explicitly listed in the context. Do NOT invent quotes.\n'
        )

        structured = self._config.llm.structured_output
        system_message = base_system_prompt + (structured_instructions if structured else "")

        count_note = (
            f"\n\nRetrieval metadata (for your reference only; do not recite verbatim):\n"
            f"- total_docs_found: {total_docs_found}\n"
            f"- documents_shown: {docs_included_in_context}\n"
        )

        user_message = (
            f"Context documents:\n\n{context}{count_note}\n\nUser question: {query}"
        )

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ]

        return {
            "messages": messages,
            "model": getattr(self, "chat_model", ""),
            "temperature": getattr(
                self,
                "temperature",
                getattr(self._config.llm, "temperature", 0.3),
            ),
            "structured": structured,
            "max_tokens": 800 if structured else None,
        }

    def generate_rag_response(
        self,
        query: str,
        context_documents: List[Dict[str, Any]],
        max_context_tokens: Optional[int] = None,
        total_docs_found: Optional[int] = None,
        prepared_request: Optional[Dict[str, Any]] = None,
    ):
        request = prepared_request or self.build_rag_request(
            query=query,
            context_documents=context_documents,
            max_context_tokens=max_context_tokens,
            total_docs_found=total_docs_found,
        )
        messages = request["messages"]
        if request.get("structured"):
            return self._structured_chat_completion(messages)
        return self.chat_completion(messages)

    def _structured_chat_completion(
        self, messages: List[Dict[str, str]]
    ) -> Optional[Dict[str, Any]]:
        try:
            response = self.client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=self.temperature,
                response_format={"type": "json_object"},
                max_tokens=800,
            )
            raw = response.choices[0].message.content or ""
        except OpenAIError as e:
            logger.error("OpenAI structured completion failed: %s", e, exc_info=True)
            return None
        except Exception as e:
            logger.error("Unexpected error in structured completion: %s", e, exc_info=True)
            return None

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("LLM returned non-JSON output; passing through as answer")
            return {"answer": raw, "citations": [], "clarification_needed": None}

        return {
            "answer": parsed.get("answer") or "",
            "citations": parsed.get("citations") or [],
            "clarification_needed": parsed.get("clarification_needed"),
        }
