import pandas as pd

from src.recommender import (
    load_and_clean,
    build_matrix,
    build_similarity,
    build_svd_scores,
    hybrid_scores
)

from src.evaluate import (
    leave_one_out_split,
    hit_rate_at_k,
    hit_rate_at_k_svd,
    holdout_split,
    precision_at_k,
    recall_at_k
)


# 1. Load and clean dataset
print("Loading dataset...")

df = load_and_clean("data/Online_Retail.csv")

print("Dataset loaded:", df.shape)


# 2. Create customer-product matrix
print("\nBuilding customer-product matrix...")

matrix = build_matrix(df)

print("Matrix shape:", matrix.shape)


# 3. Split data into training and hidden purchases
print("\nCreating train-test split...")

train, hidden = leave_one_out_split(
    matrix,
    n_customers=1000,
    min_items=5,
    seed=42
)

print("Customers selected for evaluation:", len(hidden))


# 4. Build item similarity using training data only
print("\nBuilding item similarity...")

item_sim = build_similarity(train)


# 5. Evaluate Item-Based Collaborative Filtering
print("\nEvaluating Item-Based Collaborative Filtering...")

cf_hr5, popularity_hr5 = hit_rate_at_k(
    train, hidden, item_sim, k=5
)

cf_hr10, popularity_hr10 = hit_rate_at_k(
    train, hidden, item_sim, k=10
)


# 6. Build SVD model using training data only
print("\nBuilding SVD model...")

n_components = min(50, min(train.shape) - 1)

if n_components < 1:
    raise ValueError("Not enough data to build an SVD model.")

svd_scores = build_svd_scores(
    train,
    n_components=n_components,
    seed=42
)


# 7. Evaluate SVD
print("\nEvaluating SVD...")

svd_hr5, _ = hit_rate_at_k_svd(
    train, hidden, svd_scores, k=5
)

svd_hr10, _ = hit_rate_at_k_svd(
    train, hidden, svd_scores, k=10
)


def hybrid_scorer(sim, svd):
    return lambda cust, known: hybrid_scores(
        sim[known].sum(axis=1).drop(known),
        svd.loc[cust].drop(known)
    )


one_hidden = {cust: {item} for cust, item in hidden.items()}

hybrid_hr5 = recall_at_k(train, one_hidden, hybrid_scorer(item_sim, svd_scores), k=5)

hybrid_hr10 = recall_at_k(train, one_hidden, hybrid_scorer(item_sim, svd_scores), k=10)


# 8. Compare all models
results = pd.DataFrame({
    "Model": [
        "Popularity Baseline",
        "Item-Based Collaborative Filtering",
        "SVD Matrix Factorization",
        "Hybrid (Item + SVD)"
    ],
    "Hit Rate @ 5": [
        popularity_hr5,
        cf_hr5,
        svd_hr5,
        hybrid_hr5
    ],
    "Hit Rate @ 10": [
        popularity_hr10,
        cf_hr10,
        svd_hr10,
        hybrid_hr10
    ]
})

# Convert scores into percentages
results["Hit Rate @ 5"] *= 100
results["Hit Rate @ 10"] *= 100

print("\n========== MODEL COMPARISON ==========")
print(results.round(2).to_string(index=False))

# Save results
results.to_csv("model_comparison.csv", index=False)

print("\nResults saved to model_comparison.csv")


# 9. Precision@K: hide 3 purchases per customer and rebuild the models
print("\nEvaluating Precision@K and Recall@K...")

p_train, p_hidden = holdout_split(matrix, n_customers=1000, n_hidden=3, seed=42)

p_sim = build_similarity(p_train)

p_svd = build_svd_scores(
    p_train,
    n_components=min(50, min(p_train.shape) - 1),
    seed=42
)

popularity = p_train.sum()

scorers = {
    "Popularity Baseline": lambda cust, known: popularity,
    "Item-Based Collaborative Filtering": lambda cust, known: p_sim[known].sum(axis=1),
    "SVD Matrix Factorization": lambda cust, known: p_svd.loc[cust],
    "Hybrid (Item + SVD)": hybrid_scorer(p_sim, p_svd)
}

precision = pd.DataFrame([
    {
        "Model": name,
        "Precision @ 5": precision_at_k(p_train, p_hidden, fn, k=5) * 100,
        "Precision @ 10": precision_at_k(p_train, p_hidden, fn, k=10) * 100,
        "Recall @ 5": recall_at_k(p_train, p_hidden, fn, k=5) * 100,
        "Recall @ 10": recall_at_k(p_train, p_hidden, fn, k=10) * 100
    }
    for name, fn in scorers.items()
])

print(precision.round(2).to_string(index=False))

precision.to_csv("precision_comparison.csv", index=False)

print("\nResults saved to precision_comparison.csv")