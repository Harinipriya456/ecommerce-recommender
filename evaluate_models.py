
import pandas as pd

from src.recommender import (
    load_and_clean,
    build_matrix,
    build_similarity,
    build_svd_scores
)

from src.evaluate import (
    leave_one_out_split,
    hit_rate_at_k,
    hit_rate_at_k_svd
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


# 8. Compare all models
results = pd.DataFrame({
    "Model": [
        "Popularity Baseline",
        "Item-Based Collaborative Filtering",
        "SVD Matrix Factorization"
    ],
    "Hit Rate @ 5": [
        popularity_hr5,
        cf_hr5,
        svd_hr5
    ],
    "Hit Rate @ 10": [
        popularity_hr10,
        cf_hr10,
        svd_hr10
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
