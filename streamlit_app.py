import os
import warnings

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from text_utils import clean_text

LABELS = {0: "Hate speech", 1: "Offensive language", 2: "Neither"}


def train_again():
    """Backup: rebuild the same model from the dataset (takes a few seconds)."""
    df = pd.read_csv("labeled_data.csv")[["tweet", "class"]].dropna()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                                  min_df=2, max_features=30000)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(df["tweet"], df["class"])
    return pipe


@st.cache_resource
def load_model():
    # First choice: the saved model.pkl.
    # If the scikit-learn version on the server is different and the file
    # cannot be loaded, train the same model again from labeled_data.csv.
    try:
        if os.path.exists("model.pkl"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")   # treat version warnings as errors
                model = joblib.load("model.pkl")
            model.predict(["test"])              # make sure it really works
            return model, "model.pkl"
    except Exception:
        pass
    return train_again(), "retrained from labeled_data.csv"


st.set_page_config(page_title="Hate Speech Detector")
st.title("Hate Speech and Offensive Language Detector")
st.write(
    "AIC354 Semester Project. Classifies text as **Hate speech**, "
    "**Offensive language**, or **Neither**. Trained on the Davidson et al. "
    "Twitter dataset (24,783 tweets). Predictions can be wrong."
)

model, source = load_model()

text = st.text_area("Enter a tweet / sentence", height=120)

if st.button("Predict"):
    if not text.strip():
        st.warning("Please type some text first.")
    else:
        pred = int(model.predict([text])[0])
        st.subheader(f"Prediction: {LABELS[pred]}")
        probs = model.predict_proba([text])[0]
        scores = {LABELS[int(c)]: float(p) for c, p in zip(model.classes_, probs)}
        st.bar_chart(pd.Series(scores))

st.caption(f"Model source: {source}")
