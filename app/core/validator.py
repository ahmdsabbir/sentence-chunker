INTENT_PATTERNS = {
	"how_to": ("how to"),
	"best": ("best", "top", "recommended"),
	"comparison": ("vs", "versus", "compare"),
	"buy": ("buy", "pricing", "cost"),
}


def detect_intent(text: str) -> str | None:
	lowered = text.lower()

	for intent, keywords in INTENT_PATTERNS.items():
		if any(k in lowered for k in keywords):
			return intent

	return None
