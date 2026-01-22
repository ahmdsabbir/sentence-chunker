import spacy

nlp = spacy.load("en_core_web_sm")


def extract_phrases(sentence: str):
	doc = nlp(sentence)
	phrases = set()

	for i in doc.noun_chunks:
		print(i)
	print("------------------")
	# Noun phrases
	for chunk in doc.noun_chunks:
		phrases.add(chunk.text)

	# Verb + object phrases
	for token in doc:
		if token.pos_ == "VERB":
			subtree = " ".join(t.text for t in token.subtree)
			print("#@@@@@@@@@@ ", subtree)
			phrases.add(subtree)

		# if token.pos_ == "NOUN":
		#     subtree = " ".join(t.text for t in token.subtree)
		#     phrases.add(subtree)

	return sorted(phrases)


if __name__ == "__main__":
	sent = "According to google a paediatric dental specialist focuses on children's oral health from infancy through adolescence"
	res = extract_phrases(sent)

	print("Sentence: ", sent)
	for r in res:
		print(r)
