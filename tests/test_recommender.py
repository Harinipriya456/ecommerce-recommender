import pandas as pd

from src.recommender import (
    build_matrix,
    build_similarity,
    recommend_for_customer,
    build_svd_scores,
    recommend_for_customer_svd,
)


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