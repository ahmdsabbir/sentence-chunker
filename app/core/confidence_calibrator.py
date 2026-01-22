from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from app.core.models import PhraseScore


class ConfidenceCalibrator:
	"""
	Learns how to convert PhraseScore -> final confidence.
	This replaces hand-tuned weights with data driven calibration.
	"""

	def __init__(self, model: LogisticRegression):
		self.model = model

	@staticmethod
	def features(score: PhraseScore) -> list[float]:
		return [
			score.semantic,
			score.structural,
			score.domain,
			score.entity_boost,
			score.engine_agreement,
		]

	def predict(self, score: PhraseScore) -> float:
		"""
		Returns calibrated confidence in [0, 1]
		"""

		x = np.array([self.features(score=score)])
		return float(self.model.predict_proba(x)[0, 1])

	@classmethod
	def load(cls, path: str | Path) -> "ConfidenceCalibrator":
		model = joblib.load(path)
		return cls(model)

	@classmethod
	def train(
		cls,
		dataset: Iterable[dict],
		test_size: float = 0.2,
		random_state: int = 42,
	) -> "ConfidenceCalibrator":
		"""
		dataset format:
		{
		"phrase_score": PhraseScore,
		"label": 0 | 1
		}
		"""

		X: List[list[float]] = []
		y: List[int] = []

		for row in dataset:
			X.append(cls.features(row["phrase_score"]))
			y.append(int(row["label"]))

		X = np.asarray(X)
		y = np.asarray(y)

		X_train, X_test, y_train, y_test = train_test_split(
			X, y, test_size=test_size, random_state=random_state
		)

		model = LogisticRegression(
			max_iter=1000,
			class_weight="balanced",
		)
		model.fit(X_train, y_train)

		preds = model.predict(X_test)
		print(classification_report(y_test, preds))

		return cls(model)
