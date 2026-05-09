from typing import List, Tuple

# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
from scipy.sparse import csr_matrix, issparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def compute_tfidf(
    docs: List[str],
    min_df: int = 1,
    max_df: float = 0.95,
    norm: str = "l2",
    use_idf: bool = True,
) -> Tuple[TfidfVectorizer, csr_matrix, List[str]]:
    """Build a TF-IDF matrix from preprocessed documents."""
    vectorizer = TfidfVectorizer(min_df=min_df, max_df=max_df, norm=norm, use_idf=use_idf)
    matrix = vectorizer.fit_transform(docs)
    return vectorizer, matrix, vectorizer.get_feature_names_out().tolist()


def compute_lsa(
    tfidf_matrix: csr_matrix,
    n_components: int = 100,
    random_state: int = 42,
) -> Tuple[TruncatedSVD, np.ndarray]:
    """Compute an LSA projection from a TF-IDF matrix."""
    max_components = min(tfidf_matrix.shape) - 1
    if max_components < 1:
        raise ValueError("Cannot fit LSA on a matrix with fewer than 2 rows or columns.")

    n_components = min(n_components, max_components)
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    lsa_matrix = svd.fit_transform(tfidf_matrix)
    return svd, lsa_matrix


def compute_cosine_similarity(query_vector, matrix) -> np.ndarray:
    """
    Compute cosine similarity from scratch.
    Cosine Similarity = (A . B) / (||A|| * ||B||)
    """
    # 1. Compute Dot Product
    if issparse(matrix):
        dot_product = matrix.dot(query_vector.T)
        if issparse(dot_product):
            dot_product = dot_product.toarray()
        dot_product = dot_product.ravel()
    else:
        # For dense LSA matrices
        dot_product = np.dot(matrix, query_vector.T).ravel()
        
    # 2. Compute Magnitudes (L2 Norms)
    if issparse(query_vector):
        query_norm = np.linalg.norm(query_vector.toarray())
    else:
        query_norm = np.linalg.norm(query_vector)
        
    if issparse(matrix):
        # Efficient row-wise norm for sparse matrix
        doc_norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A.ravel()
    else:
        doc_norms = np.linalg.norm(matrix, axis=1)
        
    # 3. Calculate Similarity (handling division by zero)
    norms_product = query_norm * doc_norms
    similarities = np.zeros_like(dot_product, dtype=float)
    
    non_zero_mask = norms_product != 0
    similarities[non_zero_mask] = dot_product[non_zero_mask] / norms_product[non_zero_mask]
    
    return similarities


def _rank_documents(
    query_vector: np.ndarray,
    matrix: np.ndarray,
    top_n: int = 10,
) -> List[Tuple[int, float]]:
    similarities = compute_cosine_similarity(query_vector, matrix)
    ranked = np.argsort(-similarities)
    return [
        (int(idx), float(similarities[idx]))
        for idx in ranked
        if similarities[idx] > 0
    ][:top_n]


def query_tfidf(
    query: str,
    vectorizer: TfidfVectorizer,
    tfidf_matrix: csr_matrix,
    top_n: int = 10,
) -> List[Tuple[int, float]]:
    """Rank documents for a plain TF-IDF query."""
    query_vector = vectorizer.transform([query])
    if query_vector.nnz == 0:
        return []
    return _rank_documents(query_vector, tfidf_matrix, top_n=top_n)


def query_lsa(
    query: str,
    vectorizer: TfidfVectorizer,
    lsa_model: TruncatedSVD,
    lsa_matrix: np.ndarray,
    top_n: int = 10,
) -> List[Tuple[int, float]]:
    """Rank documents using a query projected into LSA space."""
    query_vector = vectorizer.transform([query])
    if query_vector.nnz == 0:
        return []
    query_lsa = lsa_model.transform(query_vector)
    return _rank_documents(query_lsa, lsa_matrix, top_n=top_n)
