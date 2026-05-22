import spacy

print("Loading NLP Model...")

nlp = spacy.load("en_core_web_sm")

print("Reading Transcript...")

text = open("outputs/transcript.txt", encoding="utf-8").read()

doc = nlp(text)

print("\nTOKENS:\n")

for token in doc:
    print(token.text, " --> ", token.pos_)