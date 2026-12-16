"""Shared text cleaning used for training AND deployment."""
import re
from functools import lru_cache

import nltk
for _pkg in ("stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOP = set(stopwords.words("english"))
_lem = WordNetLemmatizer()

# Source-specific "giveaways" that a model could memorise instead of learning real patterns
LEAK_PATTERNS = [
    r"(?m)^\s*[A-Za-z][A-Za-z .,'/\-]{0,60}\(\s*reuters\s*\)\s*[-\u2013\u2014]*\s*",  # dateline: "WASHINGTON (Reuters) -"
    r"\(\s*reuters\s*\)",
    r"\breuters\b",
    r"featured image[^.\n]{0,80}",
    r"\bimage via[^.\n]{0,80}",
    r"21st century wire( says)?",
    r"\bgetty images?\b",
    r"pic\.twitter\.com/\S+",
    r"\b(photo|image|screenshot|screen shot|video)\s*(by|via|courtesy|credit)[^.\n]{0,60}",
    r"https?://\S+",
    r"www\.\S+",
    r"<[^>]+>",
]
LEAK_RE = [re.compile(p, re.I) for p in LEAK_PATTERNS]


def remove_leaks(text):
    if not isinstance(text, str):
        return ""
    for rx in LEAK_RE:
        text = rx.sub(" ", text)
    return text


@lru_cache(maxsize=None)
def _lemma(word):
    return _lem.lemmatize(word)


def clean(text):
    """lowercase -> remove leaks/urls/html -> letters only -> stop-words out -> lemmatize"""
    text = remove_leaks(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(_lemma(w) for w in text.split() if len(w) > 2 and w not in STOP)


def clean_batch(texts):
    return [clean(t) for t in texts]
