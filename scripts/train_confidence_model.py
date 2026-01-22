from app.core.confidence_calibrator import ConfidenceCalibrator
from app.core.models import PhraseScore

# Example: replace with real labeled data
DATASET = [
	{
		"phrase_score": PhraseScore(
			semantic=0.88,
			structural=1.0,
			domain=0.4,
			entity_boost=0.0,
			engine_agreement=0.66,
		),
		"label": 1,
	},
	{
		"phrase_score": PhraseScore(
			semantic=0.12,
			structural=0.4,
			domain=0.0,
			entity_boost=0.0,
			engine_agreement=0.33,
		),
		"label": 0,
	},
]

calibrator = ConfidenceCalibrator.train(DATASET)
calibrator.save("confidence_model.joblib")
