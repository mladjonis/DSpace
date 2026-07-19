import logging
from typing import List, Optional

from sentence_transformers import SentenceTransformer

from config import AppConfig
# import torch


logger = logging.getLogger(__name__)


class SentenceTransformerService:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self.model_name = config.llm.sentence_transformer_model
        logger.info("Loading Sentence Transformer model: %s", self.model_name)

        # self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = "cpu"
        logger.info("Using device: %s", self.device)

        self.model = SentenceTransformer(self.model_name, device=self.device)

        self.embedding_dimension = self.model.get_sentence_embedding_dimension()
        logger.info("Model loaded. Embedding dimension: %s", self.embedding_dimension)

    def cache_tag(self) -> str:
        dim = self.embedding_dimension or "unknown"
        return f"st-{self.model_name}-{dim}"

    def embedding_info(self) -> dict:
        return {
            "source": "sentence_transformers",
            "model": self.model_name,
            "dimension": self.embedding_dimension,
        }

    def create_embedding(self, text: str) -> Optional[List[float]]:
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            logger.error("Error creating embedding: %s", e, exc_info=True)
            return None

    def create_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> List[Optional[List[float]]]:
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=True
            )
            return [embedding.tolist() for embedding in embeddings]
        except Exception as e:
            logger.error("Error creating batch embeddings: %s", e, exc_info=True)
            # None for failed embeddings to differentiete between successful and failed embeddings
            return [None] * len(texts)
