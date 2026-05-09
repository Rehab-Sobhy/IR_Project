import re
from typing import List

import nltk
from nltk.tokenize import word_tokenize


def ensure_nltk_resources() -> None:
    """Download required NLTK resources if they are missing."""
    try:
        word_tokenize("test")
    except LookupError:
        nltk.download("punkt")
        nltk.download("punkt_tab")


def clean_text(text: str) -> str:
    """Lowercase text and remove non-alphabetic characters."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Convert raw text into tokens."""
    cleaned = clean_text(text)
    return word_tokenize(cleaned)
