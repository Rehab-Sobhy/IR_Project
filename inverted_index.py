import re
from typing import List, Dict
from collections import defaultdict


# =========================
# 1. Build Inverted Index
# =========================
def build_inverted_index(docs: List[List[str]]) -> Dict[str, Dict[int, int]]:
    """
    docs: list of tokenized documents
    return: term -> {doc_id: term frequency}
    """
    inverted_index = defaultdict(dict)

    for doc_id, tokens in enumerate(docs):
        for token in tokens:
            if doc_id in inverted_index[token]:
                inverted_index[token][doc_id] += 1
            else:
                inverted_index[token][doc_id] = 1

    return dict(inverted_index)


# =========================
# 2. Query Processing
# =========================
def tokenize_query(query: str) -> List[str]:
    tokens = re.findall(r"\(|\)|AND|OR|NOT|[^()\s]+", query, flags=re.IGNORECASE)
    normalized = []
    for token in tokens:
        if token.upper() in {"AND", "OR", "NOT", "(", ")"}:
            normalized.append(token.upper())
        else:
            normalized.append(token.lower())
    return normalized


def to_postfix(tokens: List[str]) -> List[str]:
    precedence = {"NOT": 3, "AND": 2, "OR": 1}
    output = []
    operators = []

    for token in tokens:
        if token in precedence:
            while operators and operators[-1] != "(" and (
                precedence[operators[-1]] > precedence[token] or
                (precedence[operators[-1]] == precedence[token] and token != "NOT")
            ):
                output.append(operators.pop())
            operators.append(token)

        elif token == "(":
            operators.append(token)

        elif token == ")":
            while operators and operators[-1] != "(":
                output.append(operators.pop())
            operators.pop()

        else:
            output.append(token)

    while operators:
        output.append(operators.pop())

    return output


# =========================
# 3. Boolean Query Execution
# =========================
def boolean_query_inverted(query: str, index: Dict[str, Dict[int, int]], total_docs: int) -> List[int]:
    tokens = tokenize_query(query)
    postfix = to_postfix(tokens)

    stack = []

    for token in postfix:
        if token == "NOT":
            operand = stack.pop()
            stack.append(set(range(total_docs)) - operand)

        elif token == "AND":
            right = stack.pop()
            left = stack.pop()
            stack.append(left & right)

        elif token == "OR":
            right = stack.pop()
            left = stack.pop()
            stack.append(left | right)

        else:
            docs = set(index.get(token, {}).keys())
            stack.append(docs)

    return sorted(list(stack[0]))


# =========================
# 4. Example Run
# =========================
if __name__ == "__main__":

    processed_docs = [
        ["comput", "scienc", "fun"],
        ["space", "scienc", "nasa"],
        ["comput", "engin"],
        ["space", "rocket"],
    ]

    # build index
    index = build_inverted_index(processed_docs)

    print("Inverted Index:")
    for term, posting in index.items():
        print(term, "->", posting)

    # queries
    print("\nQuery Results:")

    q1 = "comput AND scienc"
    q2 = "space OR comput"
    q3 = "comput AND NOT space"

    print(q1, "=>", boolean_query_inverted(q1, index, len(processed_docs)))
    print(q2, "=>", boolean_query_inverted(q2, index, len(processed_docs)))
    print(q3, "=>", boolean_query_inverted(q3, index, len(processed_docs)))