from app.brands.registry import BrandRegistry
from app.core.models import Candidate
from app.ner.base import NEREngine


class DictionaryNER(NEREngine):
	name = "dictionary_ner"

	def __init__(self, brand_registry: BrandRegistry):
		self.brand_registry = brand_registry

	def extract(self, sentence: str):
		words = sentence.split()
		entities: list[Candidate] = []
		offset = 0

		for word in words:
			start = sentence.find(word + offset)
			end = start + len(word)
			offset = end

			if self.brand_registry.match(word):
				entities.append(
					Candidate(
						text=word,
						start=start,
						end=end,
						source=self.name,
						is_entity=True,
						entity_label="BRAND",
					)
				)

		return entities
