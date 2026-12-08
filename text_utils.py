"""Shared helpers so the notebook and the web app clean text in exactly the same way.

If training and prediction clean text differently, the model sees "foreign" input
and quietly performs worse. Keeping one function in one file avoids that.
"""
import re

# Metacritic's own convention for user scores (0-10):
#   0-4 = negative, 5-7 = mixed, 8-10 = positive
LABELS = ["negative", "mixed", "positive"]


def score_to_label(score: int) -> str:
    """Turn a 0-10 user score into a sentiment class."""
    if score <= 4:
        return "negative"
    if score <= 7:
        return "mixed"
    return "positive"


_URL = re.compile(r"https?://\S+|www\.\S+")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Light cleaning on purpose.

    We lowercase, fix curly quotes, strip URLs and collapse whitespace.
    We do NOT remove stop-words or punctuation-based words: "not", "no", "never"
    flip the meaning of a review ("not good"), so deleting them would hurt.
    """
    text = str(text).lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = _URL.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    return text
