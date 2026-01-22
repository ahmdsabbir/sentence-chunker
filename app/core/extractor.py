import time
from collections import defaultdict
from typing import List

from app.core.models import Candidate, Phrase, PhraseCategory, PhraseExtractionResult
from app.core.scorer import PhraseScorer
from app.core.validator import detect_intent
from app.engines.base import PhraseEngine
from app.ner.base import NEREngine


class PhraseExtractor:
	def __init__(
		self,
		engines: List[PhraseEngine],
		ner_engines: List[NEREngine],
		scorer: PhraseScorer,
	):
		self.engines = engines
		self.ner_engines = ner_engines
		self.scorer = scorer

	def _dedupe(self, phrases: list[str]) -> list[str]:
		seen = set()
		out: list[str] = []

		for p in sorted(phrases, key=lambda x: x.confidence, reverse=True):
			key = (p.text.lower(), p.start, p.end)

			if key not in seen:
				seen.add(key)
				out.append(p)

		return out

	def extract(self, sentence: str) -> PhraseExtractionResult:
		start = time.perf_counter()

		candidates: List[Candidate] = []
		votes = defaultdict(int)

		for engine in self.engines:
			for c in engine.extract(sentence=sentence):
				candidates.append(c)
				votes[(c.text.lower(), c.start(), c.end)] += 1

		phrases: List[str] = []

		for c in candidates:
			key = (c.text.lower(), c.start, c.end)
			confidence, score, reasons = self.scorer.score(
				sentence=sentence, candidate=c, engine_votes=votes[key]
			)

			if confidence < 0.45:
				continue

			intent = detect_intent(c.text)

			phrases.append(
				Phrase(
					text=c.text,
					category=(
						PhraseCategory.INTENT
						if intent
						else PhraseCategory.ENTITY
						if c.is_entity
						else PhraseCategory.NOUN_PHRASE
					),
					subtype=c.entity_label,
					start=c.start,
					end=c.end,
					confidence=round(confidence, 3),
					score=score,
					reasons=reasons,
				)
			)

		return PhraseExtractionResult(
			sentence=sentence,
			phrases=self._dedupe(phrases=phrases),
			processing_time_ms=(time.perf_counter() - start) * 1000,
		)
