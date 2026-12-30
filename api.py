from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query

from src import recommender as rec

app = FastAPI(title="ShopSense API")


@lru_cache(maxsize=1)
def get_model():
    """Load the data and build the models once."""
    df = rec.load_and_clean("data/Online_Retail.csv")
    matrix = rec.build_matrix(df)
    return {
        "matrix": matrix,
        "names": rec.product_names(df),
        "sim": rec.build_similarity(matrix),
        "svd": rec.build_svd_scores(matrix, n_components=50),
    }


def to_list(table, score_column):
    """Turn a results table into a list the API can send."""
    return [
        {"code": str(code), "product": row["product"], "score": float(row[score_column])}
        for code, row in table.iterrows()
    ]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/popular")
def popular(n: int = Query(5, ge=1, le=20)):
    data = get_model()
    top = rec.popular_products(data["matrix"], data["names"], n)
    return to_list(top, "score")


@app.get("/similar/{code}")
def similar(code: str, n: int = Query(5, ge=1, le=20)):
    data = get_model()

    if code not in data["matrix"].columns:
        raise HTTPException(404, "Unknown product code")

    top = rec.similar_products(data["sim"], data["names"], code, n)
    return to_list(top, "similarity")


@app.get("/customers/{customer_id}/recommendations")
def recommend(customer_id: str, model: str = "hybrid", n: int = Query(5, ge=1, le=20)):
    data = get_model()
    matrix, names, sim, svd = data["matrix"], data["names"], data["sim"], data["svd"]

    if customer_id not in matrix.index:
        raise HTTPException(404, "Unknown customer")

    if model == "item":
        top = rec.recommend_for_customer(matrix, sim, names, customer_id, n)
    elif model == "svd":
        top = rec.recommend_for_customer_svd(matrix, svd, names, customer_id, n)
    elif model == "hybrid":
        top = rec.recommend_for_customer_hybrid(matrix, sim, svd, names, customer_id, n)
    else:
        raise HTTPException(400, "model must be item, svd or hybrid")

    return to_list(top, "score")