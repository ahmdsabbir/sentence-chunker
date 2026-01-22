from app.core.confidence_calibrator import ConfidenceCalibrator
from app.core.extractor import PhraseExtractor
from app.core.scorer import PhraseScorer
from app.domain.lexicon import DomainLexicon
from app.embeddings.sentence_transformer import SentenceTransformerEmbedding


def build_extractor() -> PhraseExtractor:
	embedding = SentenceTransformerEmbedding()
	domain_lexicon = DomainLexicon.load_default()

	try:
		calibrator = ConfidenceCalibrator.load("models/confidence_model.joblib")
		print("Calibrator loaded")
	except FileNotFoundError:
		calibrator = None
		print("⚠ No calibrator found, using raw scoring")

	scorer = PhraseScorer(
		embedding_service=embedding,
		domain_lexicon=domain_lexicon,
		calibrator=calibrator,
	)

	return PhraseExtractor(scorer=scorer)


if __name__ == "__main__":
	extractor = build_extractor()

	sentence = "Semantic silo builder for internal linking - Linkboss"
	phrases = extractor.extract(sentence)

	print("\nExtracted phrases:\n")
	for p in phrases:
		print(f"{p.text:30} | {p.confidence:.2f}")
