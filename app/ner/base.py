from abc import ABC, abstractmethod
from typing import List

from app.core.models import Candidate


class NEREngine(ABC):
	name: str

	@abstractmethod
	def extract(self, sentence: str) -> List[Candidate]:
		pass
