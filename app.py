
import streamlit as st
import pandas as pd

from src.recommender import (
    load_and_clean,
    build_matrix,
    build_similarity,
    build_svd_scores,
    product_names,
    similar_products,
    recommend_for_customer,
    recommend_for_customer_svd,
)

st.set_page_config(
    page_title="Product Recommender",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 E-commerce Product Recommender")
st.caption(
    "Personalised product recommendations using "
    "Collaborative Filtering and Matrix Factorization"
)


# Load and build models only once
@st.cache_resource
def load_model():

    df = load_and_clean("data/Online_Retail.csv")

    matrix = build_matrix(df)

    item_sim = build_similarity(matrix)

    names = product_names(df)

    n_components = min(50, min(matrix.shape) - 1)

    svd_scores = build_svd_scores(
        matrix,
        n_components=n_components,
        seed=42
    )

    return matrix, item_sim, names, svd_scores


with st.spinner("Loading dataset and building recommendation models..."):

    matrix, item_sim, names, svd_scores = load_model()


# Three application tabs
tab1, tab2, tab3 = st.tabs([
    "Similar products",
    "For a customer",
    "Model results"
])


# TAB 1: Similar products
with tab1:

    st.subheader("🛍️ Customers who bought this also bought...")

    labels = {
        f"{names[c]} ({c})": c
        for c in matrix.columns
    }

    choice = st.selectbox(
        "Select a product",
        sorted(labels)
    )

    n = st.slider(
        "Number of recommendations",
        3, 10, 5,
        key="n1"
    )

    recommendations = similar_products(
        item_sim,
        names,
        labels[choice],
        n
    )

    st.write("### Recommended products")

    st.dataframe(
        recommendations,
        use_container_width="stretch"
    )


# TAB 2: Personalised recommendations
with tab2:

    st.subheader("👤 Personalised product recommendations")

    customer = st.selectbox(
        "Select a customer ID",
        list(matrix.index)
    )

    n2 = st.slider(
        "Number of recommendations",
        3, 10, 5,
        key="n2"
    )

    model_choice = st.radio(
        "Choose recommendation model",
        [
            "Item-Based Collaborative Filtering",
            "SVD Matrix Factorization"
        ],
        horizontal=True
    )

    history = matrix.columns[
        matrix.loc[customer] == 1
    ]

    if len(history) < 3:
        st.warning(
            "This customer has very little purchase history. "
            "Recommendations may be less reliable."
        )

    st.write(
        f"This customer has bought **{len(history)}** different products."
    )

    st.write("Previously purchased products:")

    st.write(", ".join(names[history][:8]))

    if model_choice == "Item-Based Collaborative Filtering":

        recommendations = recommend_for_customer(
            matrix,
            item_sim,
            names,
            customer,
            n2
        )

    else:

        recommendations = recommend_for_customer_svd(
            matrix,
            svd_scores,
            names,
            customer,
            n2
        )

    st.write("### Recommended products")

    st.dataframe(
        recommendations,
        use_container_width=True
    )


# TAB 3: Model comparison results
with tab3:

    st.subheader("📊 Model performance comparison")

    st.write(
        "Hit Rate measures how often a hidden purchase "
        "appears among the recommended products."
    )

    try:

        results = pd.read_csv("model_comparison.csv")

        at5 = results.set_index("Model")["Hit Rate @ 5"]
        at10 = results.set_index("Model")["Hit Rate @ 10"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Best Hit Rate @ 5",
            f"{at5.max():.1f}%",
            at5.idxmax()
        )

        col2.metric(
            "Best Hit Rate @ 10",
            f"{at10.max():.1f}%",
            at10.idxmax()
        )

        col3.metric(
            "Customers Evaluated",
            "1,000"
        )

        st.write("### Complete model comparison")

        st.dataframe(
            results,
            use_container_width=True
        )

        st.write("### Hit Rate @ 5")

        st.bar_chart(
            results.set_index("Model")["Hit Rate @ 5"]
        )

        st.write("### Hit Rate @ 10")

        st.bar_chart(
            results.set_index("Model")["Hit Rate @ 10"]
        )

        st.caption(
            "Evaluation used the same train-test split "
            "for all three models, with one hidden purchase "
            "for each of 1,000 customers."
        )

    except FileNotFoundError:

        st.warning(
            "Model comparison file not found. "
            "Run python evaluate_models.py first."
        )
