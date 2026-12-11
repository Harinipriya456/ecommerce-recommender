import streamlit as st
from src.recommender import (
    load_and_clean, build_matrix, build_similarity,
    product_names, similar_products, recommend_for_customer,
)

st.set_page_config(page_title="Product Recommender", page_icon="🛒")
st.title("🛒 E-commerce Product Recommender")
st.caption("Item-based collaborative filtering on the Online Retail dataset")


@st.cache_resource          # build the model once, not on every click
def load_model():
    df = load_and_clean("data/online_retail.csv")
    matrix = build_matrix(df)
    return matrix, build_similarity(matrix), product_names(df)


with st.spinner("Building the model (first run takes about 30 seconds)..."):
    matrix, item_sim, names = load_model()

tab1, tab2, tab3 = st.tabs(["Similar products", "For a customer", "Model results"])

with tab1:
    st.subheader("Customers who bought this also bought...")
    labels = {f"{names[c]} ({c})": c for c in matrix.columns}
    choice = st.selectbox("Pick a product", sorted(labels))
    n = st.slider("Number of recommendations", 3, 10, 5, key="n1")
    st.dataframe(similar_products(item_sim, names, labels[choice], n), use_container_width=True)

with tab2:
    st.subheader("Personalised recommendations")
    customer = st.selectbox("Pick a customer ID", list(matrix.index))
    n2 = st.slider("Number of recommendations", 3, 10, 5, key="n2")
    history = matrix.columns[matrix.loc[customer] == 1]
    if len(history) < 3:
        st.warning("This customer has very little history, so recommendations are less reliable.")
    st.write(f"This customer has bought **{len(history)}** different products. Examples:")
    st.write(", ".join(names[history][:8]))
    st.dataframe(recommend_for_customer(matrix, item_sim, names, customer, n2), use_container_width=True)

with tab3:
    st.subheader("How well does it work?")
    st.write("Hit rate@10: how often a hidden purchase appears in the top 10 recommendations.")
    col1, col2 = st.columns(2)
    col1.metric("Item-based CF", "16.30%")
    col2.metric("Popularity baseline", "3.60%")
    st.caption("Fair evaluation: similarity built on training data only, 1,000 customers, one hidden purchase each.")