from typing import List, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


def get_stop_words() -> Set[str]:
    """Return English stop words, downloading them if needed."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords")
        return set(stopwords.words("english"))


def get_stemmer() -> PorterStemmer:
    """Return a Porter stemmer instance."""
    return PorterStemmer()


def stem_tokens(tokens: List[str], stemmer: PorterStemmer, stop_words: Set[str]) -> List[str]:
    """Stem tokens and remove stop words."""
    return [stemmer.stem(token) for token in tokens if token not in stop_words and len(token) > 1]
