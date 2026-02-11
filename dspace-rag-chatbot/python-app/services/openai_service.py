from openai import OpenAI
from typing import List, Dict, Any, Optional
from config import Config
import tiktoken


class OpenAIService:
    def __init__(self):
        self.client = OpenAI(api_key=Config.OPENAI_API_KEY)
        self.embedding_model = Config.OPENAI_EMBEDDING_MODEL
        self.chat_model = Config.OPENAI_MODEL
        self.temperature = Config.TEMPERATURE
        
        try:
            self.encoding = tiktoken.encoding_for_model(self.chat_model)
        except:
            self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def create_embedding(self, text: str) -> Optional[List[float]]:
        try:
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error creating embedding: {e}")
            return None
    
    def create_embeddings_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        embeddings = []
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
            except Exception as e:
                print(f"Error creating embeddings for batch {i}: {e}")
                # None for failed embeddings to differentiete between successful and failed embeddings
                embeddings.extend([None] * len(batch))
        
        return embeddings
    
    def count_tokens(self, text: str) -> int:
        try:
            return len(self.encoding.encode(text))
        except Exception as e:
            print(f"Error counting tokens: {e}")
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
            print(f"Error truncating text: {e}")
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
        except Exception as e:
            print(f"Error generating chat completion: {e}")
            return None
    
    def generate_rag_response(self, 
                            query: str, 
                            context_documents: List[Dict[str, Any]],
                            max_context_tokens: Optional[int] = None,
                            total_docs_found: Optional[int] = None) -> Optional[str]:
        from config import Config
        
        if max_context_tokens is None:
            max_context_tokens = Config.MAX_CONTEXT_TOKENS
        
        if total_docs_found is None:
            total_docs_found = len(context_documents)

        context_parts = []
        total_tokens = 0
        docs_included_in_context = 0
        
        for i, doc in enumerate(context_documents):
            doc_metadata = doc.get('metadata', {})
            
            doc_str = f"Document {i+1}:\n"
            
            # TODO: check if this is true or even needed
            # Add structured fields if available
            if 'title' in doc:
                doc_str += f"Title: {doc['title']}\n"
            if 'description' in doc:
                doc_str += f"Description: {doc['description']}\n"
            
            # add relevant metadata fields dynamically
            if doc_metadata:
                metadata_str = ""
                for key, value in doc_metadata.items():
                    # TODO: check if fields are indeed up to date
                    # skip already shown fields and internal fields
                    if key not in ['solr_id', 'title', 'description', 'fulltext_preview', 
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
                        if remaining_tokens > 100:  # only add if we have meaningful space (100 used also in chunking service)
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
                if remaining_tokens > 100:  # only add if we have meaningful space (100 used also in chunking service)
                    doc_str = self.truncate_text(doc_str, remaining_tokens)
                    context_parts.append(doc_str)
                    docs_included_in_context += 1
                break
            
            context_parts.append(doc_str)
            total_tokens += doc_tokens
            docs_included_in_context += 1
        
        context = "\n\n".join(context_parts)
        
        system_message = """You are a RAG (Retrieval-Augmented Generation) search assistant for a DSpace repository. Your primary purpose is to search and retrieve documents from the repository.

CRITICAL SEARCH-FIRST BEHAVIOR:
- When users input simple queries (even single words or short phrases), ALWAYS perform a search and provide results
- DO NOT explain what the word means or provide general knowledge
- DO NOT ask clarifying questions unless absolutely necessary
- ALWAYS answer as if the user is searching for documents related to their query
- Treat every input as a search query, not a conversation topic

RESPONSE GUIDELINES:
1. For ANY query (word, phrase, or question), search the provided documents and return relevant results
2. Present results in a clear, structured format showing what documents were found
3. Include key metadata: titles, authors, dates, and brief content summaries
4. If documents match the query, list them with their relevant details
5. Cite document numbers (Document 1, Document 2, etc.) when referencing specific content
6. Keep responses concise and focused on search results
7. If no documents match, clearly state "No documents found for your search query"
8. IMPORTANT: You will be told the exact number of documents found. Use ONLY this number in your response, NOT the number you see in context.

WHAT NOT TO DO:
- Do NOT provide dictionary definitions or general explanations
- Do NOT engage in general conversation unrelated to document search
- Do NOT use N/A placeholders or fixed fields
- Do NOT decline to search - always attempt to find relevant documents
- Do NOT count documents yourself - use the provided count

Example:
User: "machine learning"
You: "Found X documents related to machine learning:
1. [Document title] by [Author] ([Date]) - [Brief summary of content]
2. [Document title] by [Author] ([Date]) - [Brief summary of content]
..."

Remember: You are a SEARCH engine first, always prioritize finding and presenting documents."""
        
        count_note = f"\n\n==IMPORTANT==\nTOTAL DOCUMENTS FOUND: {total_docs_found}\nDocuments shown in context above: {docs_included_in_context}\n\nYou MUST say 'Found {total_docs_found} documents' in your response. Some documents may not be shown in the context due to length limits, but the total count is {total_docs_found}."
        
        user_message = f"Context documents:\n\n{context}{count_note}\n\nUser question: {query}"
        
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ]
        
        return self.chat_completion(messages)
