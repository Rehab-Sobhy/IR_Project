from typing import List, Set, Tuple

from stemmer import PorterStemmer, get_stop_words, get_stemmer, stem_tokens
from tokenizer import ensure_nltk_resources, tokenize


def preprocess(text: str, stemmer: PorterStemmer, stop_words: Set[str]) -> List[str]:
    """Convert raw text into stemmed tokens."""
    tokens = tokenize(text)
    return stem_tokens(tokens, stemmer, stop_words)


def init_preprocessing() -> Tuple[PorterStemmer, Set[str]]:
    """Prepare NLTK resources, stemmer, and stop words."""
    ensure_nltk_resources()
    stop_words = get_stop_words()
    stemmer = get_stemmer()
    return stemmer, stop_words
