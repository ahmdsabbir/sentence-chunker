from __future__ import annotations

from typing import Dict


class DomainLexicon:
	"""
	Domain-specific relevance scorer.

	Used to boost phrases that are known to be valuable
	in a given domain (e.g. SEO, ecommerce, SaaS).
	"""

	def __init__(self, phrase_weights: Dict[str, float]):
		self.phrase_weights = {k.lower(): float(v) for k, v in phrase_weights.items()}

	@classmethod
	def load_default(cls) -> "DomainLexicon":
		"""
		Default SEO lexicon.
		This can later be loaded from YAML / JSON.
		"""
		return cls(
			{
				"internal linking": 1.0,
				"semantic silo": 0.95,
				"keyword clustering": 0.9,
				"content strategy": 0.85,
				"link building": 0.9,
				"search intent": 0.8,
			}
		)

	def score(self, phrase: str) -> float:
		"""
		Returns a domain relevance score in [0, 1].
		"""
		phrase = phrase.lower().strip()

		# exact match
		if phrase in self.phrase_weights:
			return self.phrase_weights[phrase]

		# partial / token overlap heuristic
		score = 0.0
		for key, weight in self.phrase_weights.items():
			if key in phrase or phrase in key:
				score = max(score, weight * 0.7)

		return score
