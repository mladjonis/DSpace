from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import Config


class ChunkingService:
    
    def __init__(self):
        self.enable_chunking = Config.ENABLE_CHUNKING
        
        self.chunk_size = Config.get_chunk_size()
        self.chunk_overlap = Config.get_chunk_overlap()
        

        self.important_keywords = [
            label.lower() + ':' 
            for label in Config.FIELD_SEMANTIC_MAPPING.values()
        ]
        
        self.splitter = self._create_splitter()
        
        embedding_service = "Sentence Transformers" if Config.USE_SENTENCE_TRANSFORMERS else "OpenAI"
        overlap_percentage = int(Config.CHUNK_OVERLAP_PERCENTAGE * 100)
        splitter_type = "token-based" if hasattr(self.splitter, '_tokenizer') or hasattr(self.splitter, '_tiktoken_encoding') else "character-based"
        print(f"ChunkingService initialized: enabled={self.enable_chunking}, size={self.chunk_size}, overlap={self.chunk_overlap} ({overlap_percentage}% of chunk_size), splitter={splitter_type} (for {embedding_service})")
    
    def _create_splitter(self) -> RecursiveCharacterTextSplitter:
        separators = [
            "\n\n",
            "\n",
            ". ",
            "! ",
            "? ",
            "; ",
            ", ",
            " ",
            ""
        ]
        
        if not Config.USE_SENTENCE_TRANSFORMERS:
            # OpenAI
            try:
                print(f"Attempting to use tiktoken-based splitter for OpenAI model: {Config.OPENAI_EMBEDDING_MODEL}")
                splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                    encoding_name="cl100k_base",  # Used by text-embedding-3-* and ada-002
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    separators=separators,
                    keep_separator=True
                )
                print("Successfully initialized tiktoken-based splitter")
                return splitter
            except Exception as e:
                print(f"Warning: Could not initialize tiktoken splitter ({e}), falling back to character-based")
        else:
            # Sentence Transformers
            try:
                print(f"Attempting to use tokenizer-based splitter for Sentence Transformer model: {Config.SENTENCE_TRANSFORMER_MODEL}")
                from transformers import AutoTokenizer
                
                tokenizer = AutoTokenizer.from_pretrained(Config.SENTENCE_TRANSFORMER_MODEL)
                
                def tokenizer_length(text: str) -> int:
                    return len(tokenizer.encode(text, add_special_tokens=False))
                
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    length_function=tokenizer_length,
                    separators=separators,
                    keep_separator=True
                )
                
                splitter._tokenizer = tokenizer
                print(f"Successfully initialized tokenizer-based splitter for {Config.SENTENCE_TRANSFORMER_MODEL}")
                return splitter
            except Exception as e:
                print(f"Warning: Could not initialize tokenizer-based splitter ({e}), falling back to character-based")
        
        # Fallback
        print("Using character-based splitter (fallback)")
        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=separators,
            keep_separator=True
        )
    
    def _is_valid_chunk(self, chunk_text: str) -> bool:
        if not chunk_text:
            return False
        
        if len(chunk_text.strip()) < Config.MIN_CHUNK_SIZE:
            return False
        
        if not chunk_text.strip():
            return False
        
        has_alphanumeric = any(c.isalnum() for c in chunk_text)
        if not has_alphanumeric:
            return False
        
        return True
    
    def create_chunks(self, 
                     content: str, 
                     parent_doc_id: str,
                     metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.enable_chunking:
            return [{
                'chunk_id': parent_doc_id,
                'parent_doc_id': parent_doc_id,
                'content': content,
                'chunk_index': 0,
                'total_chunks': 1,
                'metadata': metadata,
                'is_first_chunk': True
            }]
        
        if len(content) <= self.chunk_size:
            # fits in single chunk
            return [{
                'chunk_id': parent_doc_id,
                'parent_doc_id': parent_doc_id,
                'content': content,
                'chunk_index': 0,
                'total_chunks': 1,
                'metadata': metadata,
                'is_first_chunk': True
            }]
        
        print(f"Document {parent_doc_id}: splitting {len(content)} chars into chunks")
        
        text_chunks = self.splitter.split_text(content)
        
        chunks = []
        filtered_count = 0
        
        for i, chunk_text in enumerate(text_chunks):
            if not self._is_valid_chunk(chunk_text):
                filtered_count += 1
                print(f"Warning: Filtered invalid chunk {i} from document {parent_doc_id} (length: {len(chunk_text.strip())} chars)")
                continue
            
            chunk_id = f"{parent_doc_id}-chunk{len(chunks)}"  # TODO: check if this is good enough for continuous indexing
            
            chunk_obj = {
                'chunk_id': chunk_id,
                'parent_doc_id': parent_doc_id,
                'content': chunk_text,
                'chunk_index': len(chunks),
                'total_chunks': None,
                'metadata': metadata.copy(),
                'is_first_chunk': len(chunks) == 0
            }
            
            chunk_obj['metadata']['chunk_index'] = len(chunks)
            chunk_obj['metadata']['parent_doc_id'] = parent_doc_id
            
            chunks.append(chunk_obj)
        
        total_valid_chunks = len(chunks)
        for chunk in chunks:
            chunk['total_chunks'] = total_valid_chunks
            chunk['metadata']['total_chunks'] = total_valid_chunks
        
        if filtered_count > 0:
            print(f"Document {parent_doc_id}: filtered {filtered_count} invalid chunk(s), kept {len(chunks)} valid chunk(s)")
        else:
            print(f"Document {parent_doc_id}: created {len(chunks)} chunk(s)")
        
        return chunks
    
    def create_chunks_with_preserved_structure(self,
                                               structured_content: str,
                                               parent_doc_id: str,
                                               metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.enable_chunking or len(structured_content) <= self.chunk_size:
            return self.create_chunks(structured_content, parent_doc_id, metadata)
        
        lines = structured_content.split('\n')
        important_lines = []
        other_lines = []
        
        for line in lines:
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in self.important_keywords):
                important_lines.append(line)
            else:
                other_lines.append(line)
        
        important_text = '\n'.join(important_lines)
        other_text = '\n'.join(other_lines)
        
        # Check if important text fits in first chunk with some other content
        # Strategy: First chunk = important fields + partial other content
        if len(important_text) < self.chunk_size * 0.3:  # Use max 30% for metadata
            remaining_space = self.chunk_size - len(important_text) - 2  # -2 for "\n\n"
            
            # 100 used arbitrary to have meaningfull content not just 2-3 short sentances
            if remaining_space > 100 and other_text:
                other_chunks = self.splitter.split_text(other_text)
                
                chunks = []
                filtered_count = 0
                
                if other_chunks:
                    first_chunk_content = f"{important_text}\n\n{other_chunks[0]}"
                else:
                    first_chunk_content = important_text
                
                if self._is_valid_chunk(first_chunk_content):
                    chunk_id = parent_doc_id if len(other_chunks) <= 1 else f"{parent_doc_id}-chunk0"
                    chunks.append({
                        'chunk_id': chunk_id,
                        'parent_doc_id': parent_doc_id,
                        'content': first_chunk_content,
                        'chunk_index': 0,
                        'total_chunks': None,
                        'metadata': metadata.copy(),
                        'is_first_chunk': True
                    })
                else:
                    filtered_count += 1
                    print(f"Warning: Filtered invalid first chunk from document {parent_doc_id}")
                
                # Remaining chunks
                for i, chunk_text in enumerate(other_chunks[1:], start=1):
                    if not self._is_valid_chunk(chunk_text):
                        filtered_count += 1
                        print(f"Warning: Filtered invalid chunk {i} from document {parent_doc_id} (preserved structure, length: {len(chunk_text.strip())} chars)")
                        continue
                    
                    chunk_id = f"{parent_doc_id}-chunk{len(chunks)}"
                    chunk_metadata = metadata.copy()
                    chunk_metadata['chunk_index'] = len(chunks)
                    chunk_metadata['parent_doc_id'] = parent_doc_id
                    
                    chunks.append({
                        'chunk_id': chunk_id,
                        'parent_doc_id': parent_doc_id,
                        'content': chunk_text,
                        'chunk_index': len(chunks),
                        'total_chunks': None,
                        'metadata': chunk_metadata,
                        'is_first_chunk': False
                    })
                
                total = len(chunks)
                for chunk in chunks:
                    chunk['total_chunks'] = total
                    chunk['metadata']['total_chunks'] = total
                
                if filtered_count > 0:
                    print(f"Document {parent_doc_id}: filtered {filtered_count} invalid chunk(s), kept {len(chunks)} valid chunk(s) (preserved structure)")
                else:
                    print(f"Document {parent_doc_id}: created {len(chunks)} chunk(s) (preserved structure)")
                
                return chunks
        
        return self.create_chunks(structured_content, parent_doc_id, metadata)

