from sentence_transformers import SentenceTransformer

from app.embeddings.base import EmbeddingService


class SentenceTransformerEmbedding(EmbeddingService):
	def __init__(self, model: str = "all-mpnet-base-v2"):
		self.model = SentenceTransformer(model)

	def embed(self, text: str) -> list[float]:
		return self.model.encode(text, normalize_embeddings=True).tolist()
