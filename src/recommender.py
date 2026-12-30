import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


def load_and_clean(path):
    """Load the Online Retail CSV and keep only valid purchases."""
    df = pd.read_csv(path, encoding="latin-1")
    df = df.dropna(subset=["CustomerID"])                              # need to know who bought
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]          # remove cancellations
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]              # remove returns / bad prices
    df = df.drop_duplicates()
    df["CustomerID"] = df["CustomerID"].astype(int).astype(str)
    df["Description"] = df["Description"].str.strip().str.lower()
    return df


def build_matrix(df):
    """Customer x product table: 1 if the customer bought the product."""
    return (
        df.assign(bought=1)
        .pivot_table(index="CustomerID", columns="StockCode",
                     values="bought", aggfunc="max", fill_value=0)
    )


def build_similarity(matrix):
    """Product x product cosine similarity."""
    return pd.DataFrame(cosine_similarity(matrix.T),
                        index=matrix.columns, columns=matrix.columns)


def product_names(df):
    """Map each StockCode to a readable name."""
    names = df.drop_duplicates("StockCode").set_index("StockCode")["Description"]
    return names.fillna("unknown")


def similar_products(item_sim, names, stock_code, n=5):
    """Products most often bought by the same customers as `stock_code`."""
    scores = item_sim[stock_code].drop(stock_code).sort_values(ascending=False).head(n)
    return pd.DataFrame({"product": names[scores.index], "similarity": scores.round(3)})


def recommend_for_customer(matrix, item_sim, names, customer_id, n=5):
    """Recommend products a customer hasn't bought, based on what they have bought."""
    bought_items = matrix.columns[matrix.loc[customer_id] == 1]
    scores = item_sim[bought_items].sum(axis=1).drop(bought_items)
    top = scores.sort_values(ascending=False).head(n)
    return pd.DataFrame({"product": names[top.index], "score": top.round(2)})


# --- Matrix factorization model ---

def build_svd_scores(matrix, n_components=50, seed=42):
    """Matrix factorization: a score for every customer-product pair."""
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    customer_factors = svd.fit_transform(matrix.values)      # customers x factors
    scores = customer_factors @ svd.components_              # rebuild customers x products
    return pd.DataFrame(scores.astype("float32"), index=matrix.index, columns=matrix.columns)


def recommend_for_customer_svd(matrix, svd_scores, names, customer_id, n=5):
    """Recommend unbought products with the highest factorization score."""
    bought = matrix.columns[matrix.loc[customer_id] == 1]
    top = svd_scores.loc[customer_id].drop(bought).nlargest(n)
    return pd.DataFrame({"product": names[top.index], "score": top.round(2)})


# --- Cold start: customers with no purchase history ---

def popular_products(matrix, names, n=5):
    """Products bought by the most customers, for someone with no history."""
    top = matrix.sum().sort_values(ascending=False, kind="stable").head(n)
    return pd.DataFrame({"product": names[top.index], "score": top.astype(int)})


# --- Product search ---

def search_products(labels, query):
    """Labels containing every word of the query, ignoring case."""
    words = query.lower().split()
    return [label for label in labels if all(w in label.lower() for w in words)]


# --- Hybrid model: item similarity + SVD ---

def _rescale(scores):
    """Scale scores to 0-1 so two models can be combined fairly."""
    spread = scores.max() - scores.min()
    return (scores - scores.min()) / spread if spread > 0 else scores * 0.0


def hybrid_scores(item_scores, svd_row, weight=0.5):
    """Weighted mix of both models. weight is the share given to item similarity."""
    return weight * _rescale(item_scores) + (1 - weight) * _rescale(svd_row)


def recommend_for_customer_hybrid(matrix, item_sim, svd_scores, names, customer_id, n=5):
    """Recommend unbought products using both models together."""
    bought = matrix.columns[matrix.loc[customer_id] == 1]
    item_scores = item_sim[bought].sum(axis=1).drop(bought)
    svd_row = svd_scores.loc[customer_id].drop(bought)
    top = hybrid_scores(item_scores, svd_row).nlargest(n)
    return pd.DataFrame({"product": names[top.index], "score": top.round(2)})