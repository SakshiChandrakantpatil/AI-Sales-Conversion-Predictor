import spacy
from textblob import TextBlob

print("Loading NLP Model...")

nlp = spacy.load("en_core_web_sm")

print("Reading Transcript...")

text = open("outputs/transcript.txt", encoding="utf-8").read()

doc = nlp(text)

# -------------------------
# FEATURE 1 - Word Count
# -------------------------

word_count = len([token for token in doc if token.is_alpha])

# -------------------------
# FEATURE 2 - Question Count
# -------------------------

question_count = text.count("?")

# -------------------------
# FEATURE 3 - Sentiment
# -------------------------

blob = TextBlob(text)

sentiment_score = blob.sentiment.polarity

# -------------------------
# FEATURE 4 - Product Mentions
# -------------------------

product_keywords = [
    "AC",
    "air conditioner",
    "BTU",
    "remote",
    "unit"
]

product_mentions = 0

for word in product_keywords:
    if word.lower() in text.lower():
        product_mentions += 1

# -------------------------
# FEATURE 5 - Customer Name
# -------------------------

customer_name_detected = 0

for ent in doc.ents:
    if ent.label_ == "PERSON":
        customer_name_detected = 1

# -------------------------
# DISPLAY FEATURES
# -------------------------

print("\nFEATURES EXTRACTED:\n")

print("Word Count:", word_count)
print("Question Count:", question_count)
print("Sentiment Score:", sentiment_score)
print("Product Mentions:", product_mentions)
print("Customer Name Detected:", customer_name_detected)