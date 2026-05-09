import re
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer


def build_term_document_matrix(docs: List[str]) -> Tuple[CountVectorizer, csr_matrix, List[str]]:
    """Build a term-document matrix from preprocessed documents."""
    vectorizer = CountVectorizer(binary=True, min_df=2, max_df=0.95)
    matrix = vectorizer.fit_transform(docs)
    return vectorizer, matrix, vectorizer.get_feature_names_out().tolist()


def build_inverted_index(token_lists: List[List[str]]) -> Dict[str, Set[int]]:
    """Build an inverted index from tokenized documents."""
    inverted_index: Dict[str, Set[int]] = {}
    for doc_id, tokens in enumerate(token_lists):
        for token in set(tokens):
            inverted_index.setdefault(token, set()).add(doc_id)
    return inverted_index


def _inverted_term_set(term: str, inverted_index: Dict[str, Set[int]], n_docs: int) -> Set[int]:
    return inverted_index.get(term, set())


def boolean_query_inverted_index(query: str, inverted_index: Dict[str, Set[int]], n_docs: int) -> List[int]:
    """Evaluate a boolean query against an inverted index."""
    tokens = _tokenize_query(query)
    postfix = _to_postfix(tokens)
    stack: List[Set[int]] = []
    all_docs = set(range(n_docs))

    for token in postfix:
        if token == "NOT":
            if not stack:
                raise ValueError("Invalid query: NOT takes one operand")
            operand = stack.pop()
            stack.append(all_docs - operand)
        elif token in {"AND", "OR"}:
            if len(stack) < 2:
                raise ValueError(f"Invalid query: {token} takes two operands")
            right = stack.pop()
            left = stack.pop()
            stack.append(left & right if token == "AND" else left | right)
        else:
            stack.append(_inverted_term_set(token, inverted_index, n_docs))

    if len(stack) != 1:
        raise ValueError("Invalid boolean query")

    return sorted(stack[0])


def _tokenize_query(query: str) -> List[str]:
    tokens = re.findall(r"\(|\)|AND|OR|NOT|[^()\s]+", query, flags=re.IGNORECASE)
    normalized: List[str] = []
    for token in tokens:
        upper = token.upper()
        if upper in {"AND", "OR", "NOT", "(", ")"}:
            normalized.append(upper)
        else:
            normalized.append(token.lower())
    return normalized


def _to_postfix(tokens: List[str]) -> List[str]:
    precedence = {"NOT": 3, "AND": 2, "OR": 1}
    output: List[str] = []
    operators: List[str] = []

    for token in tokens:
        if token in {"AND", "OR", "NOT"}:
            while operators:
                top = operators[-1]
                if top == "(":
                    break
                if (precedence[top] > precedence[token]) or (
                    precedence[top] == precedence[token] and token != "NOT"
                ):
                    output.append(operators.pop())
                else:
                    break
            operators.append(token)
        elif token == "(":
            operators.append(token)
        elif token == ")":
            while operators and operators[-1] != "(":
                output.append(operators.pop())
            if operators and operators[-1] == "(":
                operators.pop()
        else:
            output.append(token)

    while operators:
        output.append(operators.pop())

    return output


def _term_mask(term: str, vectorizer: CountVectorizer, matrix: csr_matrix) -> np.ndarray:
    vocabulary = vectorizer.vocabulary_
    n_docs = matrix.shape[0]
    if term not in vocabulary:
        return np.zeros(n_docs, dtype=bool)

    col = vocabulary[term]
    return matrix[:, col].toarray().ravel().astype(bool)


def boolean_query(query: str, vectorizer: CountVectorizer, matrix: csr_matrix) -> List[int]:
    """Evaluate a boolean query against the term-document matrix.

    Supported operators: AND, OR, NOT, parentheses.
    Terms are expected to be preprocessed tokens (lowercase, stemmed, stop words removed).
    """
    tokens = _tokenize_query(query)
    postfix = _to_postfix(tokens)
    stack: List[np.ndarray] = []

    for token in postfix:
        if token == "NOT":
            if not stack:
                raise ValueError("Invalid query: NOT takes one operand")
            operand = stack.pop()
            stack.append(~operand)
        elif token in {"AND", "OR"}:
            if len(stack) < 2:
                raise ValueError(f"Invalid query: {token} takes two operands")
            right = stack.pop()
            left = stack.pop()
            if token == "AND":
                stack.append(left & right)
            else:
                stack.append(left | right)
        else:
            stack.append(_term_mask(token, vectorizer, matrix))

    if len(stack) != 1:
        raise ValueError("Invalid boolean query")

    result_mask = stack[0]
    return np.where(result_mask)[0].tolist()
