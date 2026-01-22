from sklearn.metrics.pairwise import cosine_similarity

from app.core.confidence_calibrator import ConfidenceCalibrator
from app.core.models import Candidate, PhraseScore


class PhraseScorer:
	def __init__(
		self,
		embedding_service,
		domain_lexicon: set[str],
		calibrator: ConfidenceCalibrator | None = None,
	):
		self.embedding_service = embedding_service
		self.domain_lexicon = domain_lexicon
		self.calibrator = calibrator

	def score(self, sentence: str, candidate: Candidate, engine_votes: int) -> tuple:
		reasons: list[str] = []

		# Relevancy
		semantic = self._semantic(
			sentence=sentence, phrase=candidate.text, reasons=reasons
		)

		# Has correct length?
		structural = self._structural(phrase=candidate.text, reasons=reasons)

		# Is it domain-specific?
		domain = self._domain(phrase=candidate.text, reasons=reasons)

		# Named entity? (person, place, org)
		entity_boost = 0.5 if candidate.is_entity else 0.0

		# How many engines agreed? (normalized to 0-1)
		agreement = min(engine_votes / 3, 1.0)

		if candidate.is_entity:
			reasons.append("Entity boost applied")

		raw_confidence = (
			0.35 * semantic
			+ 0.2 * structural
			+ 0.2 * domain
			+ 0.15 * entity_boost
			+ 0.1 * agreement
		)

		score = PhraseScore(
			semantic=semantic,
			structural=structural,
			domain=domain,
			entity_boost=entity_boost,
			engine_agreement=agreement,
		)

		confidence = raw_confidence
		if self.calibrator is not None:
			confidence = self.calibrator.predict(score=score)
			reasons.append(f"Calibrated confidence={confidence:.2f}")
		else:
			reasons.append(f"Raw confidence={raw_confidence: .2f}")

		return (confidence, score, reasons)

	def _semantic(self, sentence: str, phrase: str, reasons: list[str]) -> float:
		s = self.embedding_service(sentence)
		p = self.embedding_service(phrase)
		score = cosine_similarity([s], [p])[0][0]

		reasons.append(f"Semantic similarity={score: .2f}")
		return float(score)

	def _structural(self, phrase: str, reasons: list[str]) -> float:
		length = len(phrase.split())

		# Sweet spot: 2-6 words
		if 2 <= length <= 6:
			reasons.append("Ideal phrase length")
			return 1.0

		# Too short
		if length == 1:
			reasons.append("Single-word penalty")
			return 0.4

		# Too long (7+ words)
		return 0.6

	def _domain(self, phrase: str, reasons: list[str]) -> float:
		if phrase.lower() in self.domain_lexicon:
			reasons.append("Domain lexicon match")
			return 0.4
		return 0.0
