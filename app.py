"""
GTA VI review sentiment app.

Run it from the project folder with:
    streamlit run app.py

Files needed in the same folder:
    text_utils.py                      (text cleaning helper)
    models/sentiment_pipeline.joblib   (saved at the end of the notebook)
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from text_utils import clean_text

MODEL_PATH = "models/sentiment_pipeline.joblib"

EXAMPLES = {
    "Positive": "Absolutely stunning world, best game I have ever played!",
    "Negative": "30 fps and constant crashes. Not worth the money.",
    "Mixed": "Pretty good story but the performance is bad and the online part feels empty.",
}


# ---------------------------------------------------------------- model
@st.cache_resource
def load_model():
    """Load the saved pipeline once (Streamlit keeps it in memory)."""
    return joblib.load(MODEL_PATH)


def explain(model, cleaned_text, class_name, top_n=8):
    """Which words pushed the model towards / away from `class_name`?

    Logistic Regression gives every word one weight per class.
    contribution = (how strongly the word shows up in this review) x (the word's weight).
    A positive contribution pushes towards the class, a negative one pushes away.
    """
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]

    k = list(clf.classes_).index(class_name)
    row = tfidf.transform([cleaned_text]).toarray()[0]   # TF-IDF values for this review
    words = tfidf.get_feature_names_out()

    present = np.flatnonzero(row)                         # only words that appear in the review
    table = pd.DataFrame({
        "word": words[present],
        "contribution": (row * clf.coef_[k])[present],
    })

    towards = table[table.contribution > 0].nlargest(top_n, "contribution")
    away = table[table.contribution < 0].nsmallest(top_n, "contribution")
    return towards, away


def detect_non_english(text):
    """The model was trained on English only. Warn if the text looks like another language."""
    try:
        from langdetect import detect
        return detect(text[:300]) != "en"
    except Exception:
        return False   # langdetect missing or text too short: just skip the warning


# ------------------------------------------------------------------- page
st.set_page_config(page_title="GTA VI Review Sentiment", page_icon="🎮")
st.title("🎮 GTA VI Review Sentiment")
st.caption(
    "Paste a player review and the model predicts whether it is negative, mixed or positive. "
    "Model: TF-IDF + Logistic Regression, trained on Metacritic user reviews (ReDI ML final project)."
)

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"Could not find `{MODEL_PATH}`. Run the notebook's last cell to save the model, "
             "and start this app from the project folder.")
    st.stop()

example = st.selectbox("Try an example", ["Write my own"] + list(EXAMPLES))
text = st.text_area("Review text", value=EXAMPLES.get(example, ""), height=160,
                    placeholder="Paste a GTA VI review here...")

if st.button("Analyse", type="primary"):
    if len(text.split()) < 3:
        st.warning("Please enter at least 3 words (the model was trained on reviews of 3+ words).")
        st.stop()

    if detect_non_english(text):
        st.warning("This doesn't look like English. The model was trained on English reviews only, "
                   "so the result may be unreliable.")

    cleaned = clean_text(text)                     # same cleaning as in training
    probs = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    best = classes[int(np.argmax(probs))]

    st.subheader(f"Prediction: {best}")
    st.write(f"Confidence: **{probs.max():.0%}**")

    for name, p in sorted(zip(classes, probs), key=lambda t: -t[1]):
        st.progress(float(p), text=f"{name}: {p:.0%}")

    if best == "mixed" or probs.max() < 0.6:
        st.info("Treat this with care. In testing, the model caught only about half of the "
                "'mixed' reviews, so it is much less reliable on in-between opinions "
                "than on clearly positive or clearly negative ones.")

    with st.expander("Why did the model say this? (words that pushed the result)"):
        towards, away = explain(model, cleaned, best)
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Pushed towards '{best}'**")
            if towards.empty:
                st.write("No strong words found.")
            else:
                st.dataframe(towards.round(3), hide_index=True)
        with right:
            st.markdown(f"**Pushed away from '{best}'**")
            if away.empty:
                st.write("None.")
            else:
                st.dataframe(away.round(3), hide_index=True)

st.divider()
st.caption(
    "Limits: trained on launch-week Metacritic reviews (English only) where the label comes from the "
    "user's own 0-10 score, so it can't read sarcasm and some labels are noisy. The model has also "
    "learned that some identity words (like \"woke\" or \"female\") appear in angry reviews, so don't use "
    "it for real moderation or decisions about people."
)
