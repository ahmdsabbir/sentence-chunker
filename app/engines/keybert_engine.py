from keybert import KeyBERT

from app.core.models import Candidate
from app.engines.base import PhraseEngine


class KeyBERTPhraseEngine(PhraseEngine):
	name = "keybert"

	def __init__(self, model: str = "all-mpnet-base-v2", top_n: int = 10):
		self.kw_model = KeyBERT(model=model)
		self.top_n = top_n

	def extract(self, sentence: str):
		keywords = self.kw_model.extract_keywords(
			sentence,
			keyphrase_ngram_range=(1, 5),
			stop_words="english",
			top_n=self.top_n,
		)

		candidates = []
		for phrase, _ in keywords:
			start = sentence.lower().find(phrase.lower())
			if start == -1:
				continue
			candidates.append(
				Candidate(
					text=phrase,
					start=start,
					end=start + len(phrase),
					source=self.name,
				)
			)

		return candidates
