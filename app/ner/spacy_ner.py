import spacy

from app.core.models import Candidate
from app.ner.base import NEREngine


class SpacyNER(NEREngine):
	name = "spacy_ner"

	def __init__(self, model: str = "en_core_web_sm"):
		self.nlp = spacy.load(model)

	def extract(self, sentence: str):
		doc = self.nlp(sentence)
		entities: list[Candidate] = []

		for ent in doc.ents:
			entities.append(
				Candidate(
					text=ent.text,
					start=ent.start_char,
					end=ent.end_char,
					source=self.name,
					is_entity=True,
					entity_label=ent.label_,
				)
			)

		return entities
