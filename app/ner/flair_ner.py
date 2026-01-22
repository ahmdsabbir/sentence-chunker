from flair.data import Sentence
from flair.models import SequenceTagger

from app.core.models import Candidate
from app.ner.base import NEREngine


class FlairNER(NEREngine):
	name = "flair_ner"

	def __init__(self, model: str = "ner"):
		self.tagger = SequenceTagger.load(model)

	def extract(self, sentence):
		sent = Sentence(sentence)
		self.tagger.predict(sent)

		entities: list[Candidate] = []

		for ent in sent.get_spans("ner"):
			entities.append(
				Candidate(
					text=ent.text,
					start=ent.start_position,
					end=ent.end_position,
					source=self.name,
					is_entity=True,
					entity_label=ent.tag,
				)
			)

		return entities
