import copy
import logging
from typing import Any, Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import AppConfig, FieldsConfig

logger = logging.getLogger(__name__)


class ChunkingService:
    def __init__(self, config: AppConfig, fields: FieldsConfig) -> None:
        self._config = config
        self._fields = fields

        indexing = config.indexing
        self.enable_chunking = indexing.enable_chunking
        self._min_chunk_size = indexing.min_chunk_size
        self._min_remaining_tokens = indexing.min_remaining_context_tokens
        self._important_text_max_ratio = indexing.important_text_max_ratio
        self._chunk_overlap_percentage = indexing.chunk_overlap_percentage
        self._use_sentence_transformers = config.llm.use_sentence_transformers
        self._openai_embedding_model = config.llm.openai_embedding_model
        self._st_model_name = config.llm.sentence_transformer_model

        self.chunk_size = config.get_chunk_size()
        self.chunk_overlap = config.get_chunk_overlap()

        self.important_keywords = [
            label.lower() + ":" for label in fields.semantic_mapping.values()
        ]

        self.splitter = self._create_splitter()

        embedding_service = (
            "Sentence Transformers"
            if self._use_sentence_transformers
            else "OpenAI"
        )
        overlap_percentage = int(self._chunk_overlap_percentage * 100)
        splitter_type = (
            "token-based"
            if hasattr(self.splitter, "_tokenizer")
            or hasattr(self.splitter, "_tiktoken_encoding")
            else "character-based"
        )
        logger.info(
            "ChunkingService initialized: enabled=%s, size=%s, overlap=%s (%s%% of chunk_size), splitter=%s (for %s)",
            self.enable_chunking,
            self.chunk_size,
            self.chunk_overlap,
            overlap_percentage,
            splitter_type,
            embedding_service,
        )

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
            "",
        ]

        if not self._use_sentence_transformers:
            try:
                logger.info(
                    "Attempting to use tiktoken-based splitter for OpenAI model: %s",
                    self._openai_embedding_model,
                )
                splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                    encoding_name="cl100k_base",  # TODO: 'cl100k_base' because its being used by 'text-embedding'
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    separators=separators,
                    keep_separator=True,
                )
                logger.info("Successfully initialized tiktoken-based splitter")
                return splitter
            except Exception as e:
                logger.warning(
                    "Could not initialize tiktoken splitter (%s); falling back to character-based",
                    e,
                )
        else:
            try:
                logger.info(
                    "Attempting to use tokenizer-based splitter for Sentence Transformer model: %s",
                    self._st_model_name,
                )
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(self._st_model_name)

                def tokenizer_length(text: str) -> int:
                    return len(tokenizer.encode(text, add_special_tokens=False))

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    length_function=tokenizer_length,
                    separators=separators,
                    keep_separator=True,
                )

                splitter._tokenizer = tokenizer
                logger.info(
                    "Successfully initialized tokenizer-based splitter for %s",
                    self._st_model_name,
                )
                return splitter
            except Exception as e:
                logger.warning(
                    "Could not initialize tokenizer-based splitter (%s); falling back to character-based",
                    e,
                )

        logger.info("Using character-based splitter (fallback)")
        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=separators,
            keep_separator=True,
        )

    def _is_valid_chunk(self, chunk_text: str) -> bool:
        if not chunk_text:
            return False

        stripped = chunk_text.strip()
        if len(stripped) < self._min_chunk_size:
            return False

        if not any(c.isalnum() for c in stripped):
            return False

        return True

    @staticmethod
    def _build_chunk_obj(
        parent_doc_id: str,
        chunk_index: int,
        content: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        chunk_metadata = copy.deepcopy(metadata)
        chunk_metadata["chunk_index"] = chunk_index
        chunk_metadata["parent_doc_id"] = parent_doc_id
        return {
            "chunk_id": f"{parent_doc_id}-chunk{chunk_index}",
            "parent_doc_id": parent_doc_id,
            "content": content,
            "chunk_index": chunk_index,
            "total_chunks": None,
            "metadata": chunk_metadata,
            "is_first_chunk": chunk_index == 0,
        }

    @staticmethod
    def _stamp_total_chunks(chunks: List[Dict[str, Any]]) -> None:
        total = len(chunks)
        for chunk in chunks:
            chunk["total_chunks"] = total
            chunk["metadata"]["total_chunks"] = total

    def create_chunks(
        self,
        content: str,
        parent_doc_id: str,
        metadata: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if not self.enable_chunking or len(content) <= self.chunk_size:
            chunks = [self._build_chunk_obj(parent_doc_id, 0, content, metadata)]
            self._stamp_total_chunks(chunks)
            return chunks

        logger.debug(
            "Document %s: splitting %d chars into chunks", parent_doc_id, len(content)
        )
        text_chunks = self.splitter.split_text(content)

        chunks: List[Dict[str, Any]] = []
        filtered_count = 0
        for i, chunk_text in enumerate(text_chunks):
            if not self._is_valid_chunk(chunk_text):
                filtered_count += 1
                logger.debug(
                    "Filtered invalid chunk %d from document %s (length: %d chars)",
                    i,
                    parent_doc_id,
                    len(chunk_text.strip()),
                )
                continue
            chunks.append(
                self._build_chunk_obj(parent_doc_id, len(chunks), chunk_text, metadata)
            )

        self._stamp_total_chunks(chunks)

        if filtered_count > 0:
            logger.info(
                "Document %s: filtered %d invalid chunk(s), kept %d valid chunk(s)",
                parent_doc_id,
                filtered_count,
                len(chunks),
            )
        else:
            logger.debug("Document %s: created %d chunk(s)", parent_doc_id, len(chunks))

        return chunks

    def create_chunks_with_preserved_structure(
        self,
        structured_content: str,
        parent_doc_id: str,
        metadata: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if not self.enable_chunking or len(structured_content) <= self.chunk_size:
            return self.create_chunks(structured_content, parent_doc_id, metadata)

        lines = structured_content.split("\n")
        important_lines: List[str] = []
        other_lines: List[str] = []
        for line in lines:
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in self.important_keywords):
                important_lines.append(line)
            else:
                other_lines.append(line)

        important_text = "\n".join(important_lines)
        other_text = "\n".join(other_lines)

        if len(important_text) >= self.chunk_size * self._important_text_max_ratio:
            return self.create_chunks(structured_content, parent_doc_id, metadata)

        remaining_space = self.chunk_size - len(important_text) - 2  # -2 for "\n\n"
        if remaining_space <= self._min_remaining_tokens or not other_text:
            return self.create_chunks(structured_content, parent_doc_id, metadata)

        other_chunks = self.splitter.split_text(other_text)

        chunks: List[Dict[str, Any]] = []
        filtered_count = 0

        first_chunk_content = (
            f"{important_text}\n\n{other_chunks[0]}" if other_chunks else important_text
        )

        if self._is_valid_chunk(first_chunk_content):
            chunks.append(
                self._build_chunk_obj(parent_doc_id, 0, first_chunk_content, metadata)
            )
        else:
            filtered_count += 1
            logger.warning("Filtered invalid first chunk from document %s", parent_doc_id)

        for i, chunk_text in enumerate(other_chunks[1:], start=1):
            if not self._is_valid_chunk(chunk_text):
                filtered_count += 1
                logger.debug(
                    "Filtered invalid chunk %d from document %s (preserved structure, length: %d chars)",
                    i,
                    parent_doc_id,
                    len(chunk_text.strip()),
                )
                continue
            chunks.append(
                self._build_chunk_obj(parent_doc_id, len(chunks), chunk_text, metadata)
            )

        self._stamp_total_chunks(chunks)

        if filtered_count > 0:
            logger.info(
                "Document %s: filtered %d invalid chunk(s), kept %d valid chunk(s) (preserved structure)",
                parent_doc_id,
                filtered_count,
                len(chunks),
            )
        else:
            logger.debug(
                "Document %s: created %d chunk(s) (preserved structure)",
                parent_doc_id,
                len(chunks),
            )

        return chunks

