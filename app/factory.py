from app.brands.registry import BrandRegistry
from app.core.extractor import PhraseExtractor
from app.core.scorer import PhraseScorer
from app.embeddings.sentence_transformer import SentenceTransformerEmbedding
from app.engines.keybert_engine import KeyBERTPhraseEngine
from app.engines.spacy_engine import SpacyPhraseEngine
from app.ner.dictionary_ner import DictionaryNER
from app.ner.spacy_ner import SpacyNER


def build_extractor() -> PhraseExtractor:
	"""
	Default extractor configuration (realtime-safe).
	"""

	# -----------------------------------------
	# Brands (SEO critical)
	# -----------------------------------------
	brand_registry = BrandRegistry.from_file("app/brands/brands.txt")

	# -----------------------------------------
	# Embeddings (semantic judge)
	# -----------------------------------------
	embedding = SentenceTransformerEmbedding()

	# -----------------------------------------
	# Engines (phrase generators)
	# -----------------------------------------
	engines = [
		SpacyPhraseEngine(),
		KeyBERTPhraseEngine(top_n=10),
	]

	# -----------------------------------------
	# NER ensemble
	# -----------------------------------------
	ner_engines = [
		DictionaryNER(brand_registry),
		SpacyNER(),
	]

	# -----------------------------------------
	# Domain lexicon
	# -----------------------------------------
	with open("app/domain/lexicon.txt", encoding="utf-8") as f:
		domain_lexicon = {line.strip().lower() for line in f if line.strip()}

	# -----------------------------------------
	# Scorer
	# -----------------------------------------
	scorer = PhraseScorer(
		embedding_service=embedding,
		domain_lexicon=domain_lexicon,
	)

	# -----------------------------------------
	# Final extractor
	# -----------------------------------------
	return PhraseExtractor(
		engines=engines,
		ner_engines=ner_engines,
		scorer=scorer,
	)
