import os
import re
import joblib
import streamlit as st

st.set_page_config(page_title="E-Commerce Sentiment Analyzer", layout="centered")
st.title("E-Commerce Clothing Review Sentiment Analyzer")
st.caption("ITP4524 Section B — TF-IDF + Logistic Regression Live Demo")

MODEL_PATH = "models/LogReg.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file `{MODEL_PATH}` not found. Run `python src/train_classical.py` first.")
    st.stop()

model = load_model()

examples = [
    "Love this dress! The fabric is super soft and it fits true to size.",
    "Not true to size at all. The material feels cheap and itchy.",
    "I wanted to love this top, but it tore after one wash.",
]

st.write("**Quick test examples:**")
cols = st.columns(3)
for i, ex in enumerate(examples):
    if cols[i].button(f"Example {i + 1}"):
        st.session_state["review_input"] = ex

review = st.text_area(
    "Enter a clothing review:",
    key="review_input",
    height=120,
    placeholder="Type or paste an English clothing review here...",
)

if st.button("Predict Sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        cleaned = clean_text(review)
        pred = model.predict([cleaned])[0]
        probs = model.predict_proba([cleaned])[0]
        pos_prob = float(probs[1])
        neg_prob = float(probs[0])

        if pred == 1:
            st.success(f"**Positive (1)** — Confidence: {pos_prob * 100:.1f}%")
        else:
            st.error(f"**Negative (0)** — Confidence: {neg_prob * 100:.1f}%")

        st.progress(pos_prob, text=f"Positive probability: {pos_prob * 100:.1f}% | Negative probability: {neg_prob * 100:.1f}%")