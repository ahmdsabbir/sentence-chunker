import spacy

from app.core.models import Candidate
from app.engines.base import PhraseEngine


class SpacyPhraseEngine(PhraseEngine):
	name = "spacy"

	def __init__(self, model: str = "en_core_web_sm"):
		self.nlp = spacy.load(model)

	def extract(self, sentence: str):
		doc = self.nlp(sentence)

		candidates: list[Candidate] = []

		for chunk in doc.noun_chunks:
			candidates.append(
				Candidate(
					text=chunk.text,
					start=chunk.start_char,
					end=chunk.end_char,
					source=self.name,
				)
			)

		for token in doc:
			if token.pos == "VERB":
				for child in token.children:
					if child.dep_ in ("dobj", "pobj"):
						span = doc[token.i : child.i + 1]

						candidates.append(
							Candidate(
								text=span.text,
								start=span.start_char,
								end=span.end_char,
								source=self.name,
							)
						)

		return candidates
