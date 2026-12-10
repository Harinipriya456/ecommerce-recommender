import pandas as pd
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
    scores = item_sim[stock_code].sort_values(ascending=False)[1:n + 1]
    return pd.DataFrame({"product": names[scores.index], "similarity": scores.round(3)})


def recommend_for_customer(matrix, item_sim, names, customer_id, n=5):
    """Recommend products a customer hasn't bought, based on what they have bought."""
    bought_items = matrix.columns[matrix.loc[customer_id] == 1]
    scores = item_sim[bought_items].sum(axis=1).drop(bought_items)
    top = scores.sort_values(ascending=False).head(n)
    return pd.DataFrame({"product": names[top.index], "score": top.round(2)})