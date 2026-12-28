import pandas as pd

from src.recommender import (
    build_matrix,
    build_similarity,
    recommend_for_customer,
    build_svd_scores,
    recommend_for_customer_svd,
    popular_products,
    search_products,
)
from src.evaluate import precision_at_k, recall_at_k
from src.recommender import recommend_for_customer_hybrid


def make_df():
    return pd.DataFrame({
        "CustomerID": ["1", "1", "2", "2", "3"],
        "StockCode":  ["A", "B", "A", "B", "A"],
    })


def test_matrix_shape():
    assert build_matrix(make_df()).shape == (3, 2)


def test_recommendation_excludes_bought_items():
    matrix = build_matrix(make_df())
    names = pd.Series({"A": "item a", "B": "item b"})
    recs = recommend_for_customer(matrix, build_similarity(matrix), names, "3", n=5)
    assert "item a" not in recs["product"].values      # customer 3 already bought A
    assert list(recs["product"]) == ["item b"]         # B is bought together with A


def test_svd_excludes_bought_items():
    matrix = build_matrix(make_df())
    scores = build_svd_scores(matrix, n_components=1)
    names = pd.Series({"A": "item a", "B": "item b"})
    recs = recommend_for_customer_svd(matrix, scores, names, "3", n=5)
    assert "item a" not in recs["product"].values      # customer 3 already bought A


def test_popular_products_ranked_by_customer_count():
    matrix = build_matrix(make_df())
    names = pd.Series({"A": "item a", "B": "item b"})
    recs = popular_products(matrix, names, n=2)
    assert list(recs["product"]) == ["item a", "item b"]
    assert list(recs["score"]) == [3, 2]


def test_search_matches_all_words_ignoring_case():
    labels = ["Lunch Bag Red (1)", "Lunch Box (2)", "Red Mug (3)"]
    assert search_products(labels, "red LUNCH") == ["Lunch Bag Red (1)"]
    assert search_products(labels, "") == labels
    assert search_products(labels, "clock") == []


def test_precision_at_k():
    train = pd.DataFrame([[1, 0, 0, 0]], index=["1"], columns=list("ABCD"))
    scores = pd.Series({"A": 9, "B": 3, "C": 2, "D": 1})
    result = precision_at_k(train, {"1": {"B", "D"}}, lambda c, k: scores, k=2)
    assert result == 0.5                  # top 2 are B and C, one is hidden


def test_recall_at_k():
    train = pd.DataFrame([[1, 0, 0, 0]], index=["1"], columns=list("ABCD"))
    scores = pd.Series({"A": 9, "B": 3, "C": 2, "D": 1})
    result = recall_at_k(train, {"1": {"B", "C", "D"}}, lambda c, k: scores, k=2)
    assert abs(result - 2 / 3) < 1e-9     # B and C found, D missed


def test_hybrid_excludes_bought_items():
    matrix = build_matrix(make_df())
    names = pd.Series({"A": "item a", "B": "item b"})
    recs = recommend_for_customer_hybrid(
        matrix, build_similarity(matrix),
        build_svd_scores(matrix, n_components=1), names, "3"
    )
    assert list(recs["product"]) == ["item b"]