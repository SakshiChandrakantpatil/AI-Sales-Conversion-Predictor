import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

print("Loading Dataset...")

data = pd.read_csv("data/sales_features.csv")

print("\nDataset:\n")
print(data)

# -----------------------------
# INPUT FEATURES
# -----------------------------

X = data[
    [
        "word_count",
        "question_count",
        "sentiment_score",
        "product_mentions",
        "customer_name_detected"
    ]
]

# -----------------------------
# OUTPUT LABEL
# -----------------------------

y = data["converted"]

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# MODEL TRAINING
# -----------------------------

print("\nTraining Model...")

model = LogisticRegression()

model.fit(X_train, y_train)

print("Model Training Completed")

# -----------------------------
# SAMPLE PREDICTION
# -----------------------------

sample_customer = pd.DataFrame(
    [[44, 3, -0.01, 5, 1]],
    columns=[
        "word_count",
        "question_count",
        "sentiment_score",
        "product_mentions",
        "customer_name_detected"
    ]
)

prediction = model.predict(sample_customer)

print("\nPrediction Result:\n")

if prediction[0] == 1:
    print("Customer is LIKELY to CONVERT")
else:
    print("Customer is NOT likely to convert")