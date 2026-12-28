import numpy as np


def leave_one_out_split(matrix, n_customers=1000, min_items=5, seed=42):
    """Hide one purchase for a sample of customers. Returns (train_matrix, hidden)."""
    rng = np.random.default_rng(seed)
    counts = matrix.sum(axis=1)
    eligible = counts[counts >= min_items].index          # need enough history to test
    sample = rng.choice(eligible, size=min(n_customers, len(eligible)), replace=False)

    train = matrix.copy()
    hidden = {}
    for cust in sample:
        bought = matrix.columns[matrix.loc[cust] == 1]
        item = bought[rng.integers(len(bought))]
        train.loc[cust, item] = 0                          # remove it from training data
        hidden[cust] = item
    return train, hidden


def hit_rate_at_k(train, hidden, item_sim, k=10):
    """Share of customers whose hidden item appears in the top k. Returns (model, popularity)."""
    popularity = train.sum().sort_values(ascending=False)
    model_hits = pop_hits = 0
    for cust, item in hidden.items():
        known = train.columns[train.loc[cust] == 1]
        scores = item_sim[known].sum(axis=1).drop(known)
        model_hits += item in scores.nlargest(k).index
        pop_hits += item in popularity.drop(known).head(k).index
    n = len(hidden)

    return model_hits / n, pop_hits / n


def hit_rate_at_k_svd(train, hidden, svd_scores, k=10):
    """
    Evaluate SVD recommendations using hidden purchases.
    Returns SVD hit rate and popularity baseline hit rate.
    """

    popularity = train.sum().sort_values(ascending=False)

    svd_hits = 0
    pop_hits = 0

    for cust, item in hidden.items():

        # Products already purchased by the customer
        known = train.columns[train.loc[cust] == 1]

        # SVD scores for products not yet purchased
        scores = svd_scores.loc[cust].drop(known, errors="ignore")

        # Top K SVD recommendations
        top_svd = scores.nlargest(k).index

        # Top K popularity recommendations
        top_pop = popularity.drop(known, errors="ignore").head(k).index

        # Check whether hidden product was recommended
        svd_hits += item in top_svd
        pop_hits += item in top_pop

    total = len(hidden)

    if total == 0:
        return 0.0, 0.0

    return svd_hits / total, pop_hits / total


# --- Precision@K ---

def holdout_split(matrix, n_customers=1000, n_hidden=3, min_items=8, seed=42):
    """Hide several purchases per customer. Returns (train_matrix, hidden)."""
    rng = np.random.default_rng(seed)
    counts = matrix.sum(axis=1)
    eligible = counts[counts >= min_items].index
    sample = rng.choice(eligible, size=min(n_customers, len(eligible)), replace=False)

    train = matrix.copy()
    hidden = {}
    for cust in sample:
        bought = matrix.columns[matrix.loc[cust] == 1]
        items = rng.choice(bought, size=n_hidden, replace=False)
        train.loc[cust, items] = 0
        hidden[cust] = set(items)
    return train, hidden


def precision_at_k(train, hidden, score_fn, k=10):
    """Average share of the top k recommendations that are hidden purchases."""
    total = 0.0
    for cust, items in hidden.items():
        known = train.columns[train.loc[cust] == 1]
        top = score_fn(cust, known).drop(known, errors="ignore").nlargest(k).index
        total += len(items.intersection(top)) / k
    return total / len(hidden) if hidden else 0.0


def recall_at_k(train, hidden, score_fn, k=10):
    """Average share of the hidden purchases that appear in the top k."""
    total = 0.0
    for cust, items in hidden.items():
        known = train.columns[train.loc[cust] == 1]
        top = score_fn(cust, known).drop(known, errors="ignore").nlargest(k).index
        total += len(items.intersection(top)) / len(items)
    return total / len(hidden) if hidden else 0.0