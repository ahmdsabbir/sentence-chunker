from __future__ import annotations


class BrandRegistry:
	"""
	Fast dictionary-based brand matcher.

	Used as a fallback and override for NER
	"""

	def __init__(self, brands: set[str]):
		self.brands = {b.strip().lower() for b in brands if b.strip()}

	@classmethod
	def from_file(cls, path: str) -> "BrandRegistry":
		with open(path, "r", encoding="utf-8") as f:
			brands = {line.strip() for line in f if line.strip()}

		return cls(brands)

	def match(self, text: str) -> bool:
		return text.lower() in self.brands
