from app.core.extractor import PhraseExtractor
from app.factory import build_extractor


def benchmark(extractor: PhraseExtractor, cases: list[tuple[str, set[str]]]) -> float:
	"""
	Simple recall-oriented benchmark.

	cases: list of (sentence, expected_phrases)
	expected_phrases must be lowercase.
	"""
	total = 0
	hits = 0

	for sentence, expected in cases:
		result = extractor.extract(sentence=sentence)
		found = {p.text.lower() for p in result.phrases}

		total += len(expected)
		hits += len(expected & found)

		# Per-sentence debug output (VERY useful early on)
		print("=" * 60)
		print(f"Sentence: {sentence}")
		print(f"Expected: {sorted(expected)}")
		print(f"Found   : {sorted(found)}")
		print(f"Hits    : {sorted(expected & found)}")

	return hits / total if total else 0.0


if __name__ == "__main__":
	# --------------------------------------------------
	# Example benchmark cases
	# --------------------------------------------------
	CASES: list[tuple[str, set[str]]] = [
		(
			"Semantic silo builder for internal linking - Linkboss",
			{
				"semantic silo builder",
				"internal linking",
				"linkboss",
			},
		),
		(
			"How to build internal links using SEO tools",
			{
				"how to build",
				"internal links",
				"seo tools",
			},
		),
		(
			"Best keyword research tools for content marketing",
			{
				"keyword research tools",
				"content marketing",
				"best",
			},
		),
	]

	# --------------------------------------------------
	# Build extractor (example – adjust to your setup)
	# --------------------------------------------------
	extractor = build_extractor()  # <-- your factory / wiring code

	score = benchmark(extractor, CASES)

	print("\n" + "#" * 60)
	print(f"OVERALL RECALL SCORE: {score:.3f}")
	print("#" * 60)
