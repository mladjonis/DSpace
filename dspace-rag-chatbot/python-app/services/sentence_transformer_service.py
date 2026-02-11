from sentence_transformers import SentenceTransformer
from typing import List, Optional
from config import Config
#import torch


class SentenceTransformerService:
    def __init__(self):
        self.model_name = Config.SENTENCE_TRANSFORMER_MODEL
        print(f"Loading Sentence Transformer model: {self.model_name}")
        
        #self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = 'cpu'
        print(f"Using device: {self.device}")
        
        self.model = SentenceTransformer(self.model_name, device=self.device)
        
        self.embedding_dimension = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.embedding_dimension}")
    
    def create_embedding(self, text: str) -> Optional[List[float]]:
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            print(f"Error creating embedding: {e}")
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
            print(f"Error creating batch embeddings: {e}")
            # None for failed embeddings to differentiete between successful and failed embeddings
            return [None] * len(texts)
    



