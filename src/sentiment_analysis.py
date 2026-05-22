from textblob import TextBlob

print("Reading Transcript...")

text = open("outputs/transcript.txt", encoding="utf-8").read()

blob = TextBlob(text)

print("\nSentiment Analysis Result:\n")

print("Polarity:", blob.sentiment.polarity)
print("Subjectivity:", blob.sentiment.subjectivity)

if blob.sentiment.polarity > 0:
    print("\nCustomer Sentiment: POSITIVE")
elif blob.sentiment.polarity < 0:
    print("\nCustomer Sentiment: NEGATIVE")
else:
    print("\nCustomer Sentiment: NEUTRAL")
    