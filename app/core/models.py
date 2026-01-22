from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional


class PhraseCategory(str, Enum):
	ENTITY = "entity"
	NOUN_PHRASE = "noun_phrase"
	VERB_PHRASE = "verb_phrase"
	DOMAIN = "domain"
	INTENT = "intent"


@dataclass(slots=True)
class PhraseScore:
	semantic: float
	structural: float
	domain: float
	entity_boost: float
	engine_agreement: float


@dataclass(slots=True)
class Phrase:
	text: str
	category: PhraseCategory
	subtype: Optional[str]
	start: int
	end: int
	confidence: float
	score: PhraseScore
	reasons: List[str]


@dataclass(slots=True)
class PhraseExtractionResult:
	sentence: str
	phrases: List[Phrase]
	processing_time_ms: float


@dataclass(slots=True)
class Candidate:
	"""
	Engine-level phrase candidate.
	"""

	text: str
	start: int
	end: int
	source: str
	is_entity: bool = False
	entity_label: Optional[str] = None
