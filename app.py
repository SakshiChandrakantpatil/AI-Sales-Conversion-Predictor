import streamlit as st
import whisper
import spacy
import pandas as pd
from textblob import TextBlob
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import tempfile

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="AI Sales Conversion Predictor",
    page_icon="📞",
    layout="wide"
)

# -------------------------------------------------
# TITLE
# -------------------------------------------------

st.title("📞 AI Sales Conversion Prediction System")

st.markdown("""
This AI system analyzes customer sales calls using:

- Speech-to-Text
- Natural Language Processing
- Sentiment Analysis
- Machine Learning

and predicts whether the customer is likely to convert.
""")

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------

@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")

@st.cache_resource
def load_spacy_model():
    return spacy.load("en_core_web_sm")

whisper_model = load_whisper_model()

nlp = load_spacy_model()

# -------------------------------------------------
# TRAIN ML MODEL
# -------------------------------------------------

@st.cache_resource
def train_model():

    data = pd.read_csv("data/sales_features.csv")

    X = data[
        [
            "word_count",
            "question_count",
            "sentiment_score",
            "product_mentions",
            "customer_name_detected"
        ]
    ]

    y = data["converted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = LogisticRegression()

    model.fit(X_train, y_train)

    return model

model = train_model()

# -------------------------------------------------
# AUDIO UPLOAD
# -------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Customer Call Audio",
    type=["wav", "mp3", "m4a"]
)

# -------------------------------------------------
# MAIN PROCESS
# -------------------------------------------------

if uploaded_file:

    st.success("Audio Uploaded Successfully ✅")

    if st.button("Analyze Customer Call"):

        # ---------------------------------------------
        # SAVE TEMP AUDIO FILE
        # ---------------------------------------------

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:

            tmp.write(uploaded_file.read())

            temp_audio_path = tmp.name

        # ---------------------------------------------
        # SPEECH TO TEXT
        # ---------------------------------------------

        with st.spinner("Converting Speech to Text..."):

            result = whisper_model.transcribe(temp_audio_path)

            transcript = result["text"]

        # ---------------------------------------------
        # SHOW TRANSCRIPT
        # ---------------------------------------------

        st.subheader("📝 Transcript")

        st.write(transcript)

        # ---------------------------------------------
        # NLP PROCESSING
        # ---------------------------------------------

        doc = nlp(transcript)

        # ---------------------------------------------
        # SENTIMENT ANALYSIS
        # ---------------------------------------------

        blob = TextBlob(transcript)

        sentiment_score = blob.sentiment.polarity

        subjectivity = blob.sentiment.subjectivity

        st.subheader("😊 Sentiment Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Polarity", round(sentiment_score, 3))

        with col2:
            st.metric("Subjectivity", round(subjectivity, 3))

        if sentiment_score > 0:

            st.success("Customer Sentiment: POSITIVE")

        elif sentiment_score < 0:

            st.error("Customer Sentiment: NEGATIVE")

        else:

            st.warning("Customer Sentiment: NEUTRAL")

        # ---------------------------------------------
        # NAMED ENTITY RECOGNITION
        # ---------------------------------------------

        st.subheader("🏷 Named Entities")

        entities_found = []

        for ent in doc.ents:

            entities_found.append({
                "Entity": ent.text,
                "Type": ent.label_
            })

        if entities_found:

            entity_df = pd.DataFrame(entities_found)

            st.dataframe(entity_df)

        else:

            st.info("No entities detected")

        # ---------------------------------------------
        # FEATURE ENGINEERING
        # ---------------------------------------------

        word_count = len([token for token in doc if token.is_alpha])

        question_count = transcript.count("?")

        product_keywords = [
            "AC",
            "air conditioner",
            "BTU",
            "remote",
            "unit"
        ]

        product_mentions = 0

        for word in product_keywords:

            if word.lower() in transcript.lower():

                product_mentions += 1

        customer_name_detected = 0

        for ent in doc.ents:

            if ent.label_ == "PERSON":

                customer_name_detected = 1

        # ---------------------------------------------
        # DISPLAY FEATURES
        # ---------------------------------------------

        st.subheader("⚙ Extracted Features")

        feature_df = pd.DataFrame({

            "Feature": [
                "Word Count",
                "Question Count",
                "Sentiment Score",
                "Product Mentions",
                "Customer Name Detected"
            ],

            "Value": [
                word_count,
                question_count,
                round(sentiment_score, 3),
                product_mentions,
                customer_name_detected
            ]
        })

        st.table(feature_df)

        # ---------------------------------------------
        # ML PREDICTION
        # ---------------------------------------------

        sample_customer = pd.DataFrame(

            [[
                word_count,
                question_count,
                sentiment_score,
                product_mentions,
                customer_name_detected
            ]],

            columns=[
                "word_count",
                "question_count",
                "sentiment_score",
                "product_mentions",
                "customer_name_detected"
            ]
        )

        prediction = model.predict(sample_customer)

        st.subheader("📈 Sales Conversion Prediction")

        if prediction[0] == 1:

            st.success("Customer is LIKELY to CONVERT ✅")

        else:

            st.error("Customer is NOT likely to CONVERT ❌")

        st.balloons()