import os
from urllib.parse import quote

import requests
import streamlit as st
import pandas as pd
from pathlib import Path

from src.recommender import (
    load_and_clean,
    build_matrix,
    product_names,
    search_products,
)


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ShopSense | Product Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: #F7F7FC;
    color: #292744;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #ECEAF5;
}

section[data-testid="stSidebar"] h1 {
    color: #6252DF !important;
}

h1, h2, h3 {
    color: #292744 !important;
}

.hero {
    background: linear-gradient(120deg, #5546D9, #9278F5);
    padding: 42px;
    border-radius: 22px;
    margin-bottom: 30px;
    box-shadow: 0 10px 30px rgba(98,82,223,0.15);
}

.hero h1 {
    color: white !important;
    font-size: 38px;
    margin: 12px 0;
}

.hero p {
    color: #F4F0FF !important;
    font-size: 16px;
}

.hero-tag {
    background: rgba(255,255,255,0.2);
    display: inline-block;
    padding: 8px 14px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 1px;
    color: white;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #ECEAF5;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 3px 12px rgba(60,45,120,0.04);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 16px;
    border-color: #ECEAF5;
}

.stButton > button {
    background: #6252DF;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 18px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #4938C6;
    color: white;
    border: none;
}

.product-card {
    background: white;
    border: 1px solid #E9E6F5;
    border-radius: 14px;
    padding: 18px;
    min-height: 170px;
    margin-bottom: 20px;
}

.product-number {
    color: #7768E8;
    font-size: 12px;
    font-weight: bold;
}

.product-name {
    color: #292744;
    font-size: 17px;
    font-weight: bold;
    margin: 15px 0;
}

.product-code {
    color: #77748A;
    font-size: 13px;
}

.score-value {
    color: #6252DF;
    font-size: 21px;
    font-weight: bold;
}

.footer {
    text-align: center;
    padding: 28px;
    margin-top: 40px;
    background: white;
    border: 1px solid #ECEAF5;
    border-radius: 15px;
}

.footer h3 {
    color: #5546D9 !important;
}

.footer p {
    color: #77748A;
    font-size: 13px;
}

.info-banner {
    background: #EFEDFF;
    border-left: 4px solid #7565E8;
    color: #5145A6;
    padding: 15px;
    border-radius: 10px;
    margin: 15px 0;
}

</style>
""", unsafe_allow_html=True)


def render_html(html):
    # Remove indentation and blank lines so Markdown doesn't treat HTML as code
    clean = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


# =====================================================
# API CLIENT
# =====================================================

API_URL = os.getenv("SHOPSENSE_API_URL", "http://127.0.0.1:8000")


def fetch(path, score_column="score", **params):
    """Get recommendations from the API. Shows a message and returns None on failure."""
    try:
        response = requests.get(f"{API_URL}{path}", params=params, timeout=120)
    except requests.RequestException:
        st.error("Cannot reach the recommendation API. Start it with: uvicorn api:app")
        return None
    if not response.ok:
        try:
            detail = response.json().get("detail", response.reason)
        except ValueError:
            detail = response.reason
        st.error(f"Request failed ({response.status_code}): {detail}")
        return None
    frame = pd.DataFrame(response.json(), columns=["code", "product", "score"])
    return frame.set_index("code").rename(columns={"score": score_column})


# =====================================================
# 3. LOAD DATA AND BUILD MODELS
# =====================================================

@st.cache_resource(show_spinner=False)
def load_model():

    base_path = Path(__file__).parent

    data_path = base_path / "data" / "Online_Retail.csv"

    df = load_and_clean(str(data_path))

    matrix = build_matrix(df)

    names = product_names(df)

    return df, matrix, names


try:

    with st.spinner("Loading ShopSense recommendation engine..."):

        df, matrix, names = load_model()

except FileNotFoundError:

    st.error("Dataset not found. Place it at data/Online_Retail.csv and reload.")

    st.stop()

except Exception as e:

    st.error(f"Unable to load the dataset: {e}")

    st.stop()


# =====================================================
# 4. NAVIGATION
# =====================================================

page_options = [
    "🏠 Dashboard",
    "🛍️ Similar Products",
    "👤 Customer Insights",
    "📊 Model Analytics"
]

if "page" not in st.session_state:
    st.session_state["page"] = page_options[0]

if st.session_state["page"] not in page_options:
    st.session_state["page"] = page_options[0]


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <h1 style="
        font-size:29px;
        color:#6252DF;
        margin-bottom:5px;
    ">
        🛍️ ShopSense
    </h1>

    <p style="font-size:14px;">
        Product Intelligence Platform
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Navigation")

    st.radio(
        "Navigate",
        page_options,
        key="page",
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Technology")

    st.markdown("""
    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Collaborative Filtering
    - Truncated SVD
    """)

    st.divider()

    st.caption("ShopSense | ML Recommendation System")
    st.caption("Version 1.0")


# =====================================================
# 6. PRODUCT CARD FUNCTION
# =====================================================

def display_product_cards(
    recommendations,
    score_column,
    score_label="Recommendation Score",
    score_format=".3f"
):

    if recommendations is None or recommendations.empty:

        st.warning("No recommendations available.")

        return

    st.markdown("### ✨ Recommended Products")

    columns = st.columns(3)

    for i, (stock_code, row) in enumerate(
        recommendations.iterrows()
    ):

        with columns[i % 3]:

            product = str(row["product"]).title()

            score = float(row[score_column])

            render_html(
                f"""
                <div class="product-card">

                    <div class="product-number">
                        PRODUCT #{i + 1}
                    </div>

                    <div class="product-name">
                        🛍️ {product}
                    </div>

                    <div class="product-code">
                        Stock Code: {stock_code}
                    </div>

                    <div class="score-value">
                        {score:{score_format}}
                    </div>

                    <div class="product-code">
                        {score_label}
                    </div>

                </div>
                """
            )


def go_to(page):
    # Runs before the next rerun, so the sidebar radio can still be updated
    st.session_state["page"] = page


# =====================================================
# 7. DASHBOARD
# =====================================================

if st.session_state["page"] == "🏠 Dashboard":

    render_html("""
    <div class="hero">

        <div class="hero-tag">
            ✨ AI-POWERED SHOPPING INTELLIGENCE
        </div>

        <h1>Welcome to ShopSense 🛍️</h1>

        <p>
            Discover smarter shopping experiences with
            personalised product recommendations.
        </p>

    </div>
    """)

    st.title("Dashboard Overview")

    st.write(
        "A quick overview of your e-commerce dataset "
        "and recommendation engine."
    )

    # Statistics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{matrix.shape[0]:,}")

    col2.metric("Total Products", f"{matrix.shape[1]:,}")

    col3.metric("Total Transactions", f"{len(df):,}")

    col4.metric("ML Models", "03")

    st.divider()

    # Models

    st.subheader("🧠 Recommendation Engine")

    c1, c2 = st.columns(2)

    with c1:

        with st.container(border=True):

            st.markdown("### 🛍️ Item-Based Collaborative Filtering")

            st.write(
                "Finds similar products using customer "
                "purchasing patterns and cosine similarity."
            )

    with c2:

        with st.container(border=True):

            st.markdown("### 🧠 SVD Matrix Factorization")

            st.write(
                "Identifies latent customer-product relationships "
                "to generate personalised recommendations."
            )

    st.divider()

    # Dataset

    st.subheader("📦 Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("🚀 Explore ShopSense")

    a, b, c = st.columns(3)

    with a:

        with st.container(border=True):

            st.markdown("### 🛍️ Similar Products")

            st.write("Discover related products.")

            st.button("Explore Products", on_click=go_to, args=("🛍️ Similar Products",))

    with b:

        with st.container(border=True):

            st.markdown("### 👤 Customer Insights")

            st.write("Generate personalised recommendations.")

            st.button("Explore Customers", on_click=go_to, args=("👤 Customer Insights",))

    with c:

        with st.container(border=True):

            st.markdown("### 📊 Model Analytics")

            st.write("Compare model performance.")

            st.button("View Analytics", on_click=go_to, args=("📊 Model Analytics",))


# =====================================================
# 8. SIMILAR PRODUCTS
# =====================================================

elif st.session_state["page"] == "🛍️ Similar Products":

    render_html("""
    <div class="hero">

        <div class="hero-tag">
            🛍️ PRODUCT DISCOVERY
        </div>

        <h1>Similar Products</h1>

        <p>
            Discover products purchased by customers
            with similar buying behaviour.
        </p>

    </div>
    """)

    st.subheader("Find Related Products")

    labels = {
        f"{str(names.get(code, 'Unknown')).title()} ({code})": code
        for code in matrix.columns
    }

    query = st.text_input(
        "Search by description or stock code",
        placeholder="e.g. lunch bag"
    )

    matches = search_products(sorted(labels.keys()), query)

    if matches:

        st.caption(f"{len(matches):,} matching products")

    else:

        st.warning("No products match your search. Try a different word.")

    choice = st.selectbox(
        "Select a product",
        matches
    )

    n = st.slider(
        "Number of recommendations",
        3, 10, 5,
        key="similar_n"
    )

    if st.button("✨ Find Similar Products", disabled=choice is None):

        recommendations = fetch(
            f"/similar/{quote(str(labels[choice]))}", "similarity", n=n
        )

        st.session_state["similar_results"] = recommendations
        st.session_state["similar_key"] = (choice, n) if recommendations is not None else None

    if st.session_state.get("similar_key") == (choice, n):

        display_product_cards(
            st.session_state["similar_results"],
            "similarity"
        )

        # Space between the product cards and the data panel
        st.markdown('<div style="height: 32px;"></div>', unsafe_allow_html=True)

        with st.expander("View detailed recommendation data"):

            st.dataframe(
                st.session_state["similar_results"],
                use_container_width=True
            )


# =====================================================
# 9. CUSTOMER INSIGHTS
# =====================================================

elif st.session_state["page"] == "👤 Customer Insights":

    render_html("""
    <div class="hero">

        <div class="hero-tag">
            👤 PERSONALIZED SHOPPING
        </div>

        <h1>Customer Insights</h1>

        <p>
            Understand customer purchasing patterns and
            discover personalised product recommendations.
        </p>

    </div>
    """)

    st.subheader("Customer Recommendation Centre")

    new_customer = st.toggle("New customer (no purchase history)")

    if new_customer:

        st.info(
            "There is no history to learn from yet, so these are "
            "the products bought by the most customers."
        )

        n = st.slider(
            "Number of recommendations",
            3, 10, 5,
            key="new_customer_n"
        )

        popular = fetch("/popular", n=n)

        if popular is not None:

            display_product_cards(
                popular,
                "score",
                score_label="Customers who bought this",
                score_format=",.0f"
            )

    else:

        customer = st.selectbox(
            "Select Customer ID",
            list(matrix.index)
        )

        n = st.slider(
            "Number of recommendations",
            3, 10, 5,
            key="customer_n"
        )

        model_choice = st.radio(
            "Choose Recommendation Model",
            [
                "Item-Based Collaborative Filtering",
                "SVD Matrix Factorization",
                "Hybrid (Item + SVD)"
            ],
            horizontal=True
        )

        history = matrix.columns[
            matrix.loc[customer] == 1
        ]

        st.divider()

        st.subheader("📌 Customer Overview")

        col1, col2 = st.columns(2)

        col1.metric("Customer ID", str(customer))

        col2.metric("Products Purchased", len(history))

        if len(history) < 3:

            st.warning(
                "This customer has very little purchase history. "
                "Recommendations may be less reliable."
            )

        st.markdown("### Previously Purchased Products")

        previous_products = names.reindex(history).dropna().tolist()

        if previous_products:

            st.write(
                ", ".join(
                    str(x).title()
                    for x in previous_products[:15]
                )
            )

        else:

            st.info("No purchase history available.")

        st.divider()

        if st.button("✨ Generate Recommendations"):

            model = {
                "Item-Based Collaborative Filtering": "item",
                "SVD Matrix Factorization": "svd",
                "Hybrid (Item + SVD)": "hybrid",
            }[model_choice]

            recommendations = fetch(
                f"/customers/{customer}/recommendations", model=model, n=n
            )

            st.session_state["customer_results"] = recommendations

            st.session_state["customer_model"] = model_choice

            st.session_state["customer_key"] = (
                (customer, model_choice, n) if recommendations is not None else None
            )

        if st.session_state.get("customer_key") == (customer, model_choice, n):

            st.info(
                f"Model: {st.session_state['customer_model']}"
            )

            display_product_cards(
                st.session_state["customer_results"],
                "score"
            )


# =====================================================
# 10. MODEL ANALYTICS
# =====================================================

elif st.session_state["page"] == "📊 Model Analytics":

    render_html("""
    <div class="hero">

        <div class="hero-tag">
            📊 MACHINE LEARNING PERFORMANCE
        </div>

        <h1>Model Analytics</h1>

        <p>
            Evaluate and compare recommendation
            algorithm performance.
        </p>

    </div>
    """)

    st.subheader("📈 Model Performance Comparison")

    st.write(
        "Hit Rate measures how often a hidden purchase "
        "appears among recommended products."
    )

    results_path = Path(__file__).parent / "model_comparison.csv"

    if results_path.exists():

        try:

            results = pd.read_csv(results_path)

            required = [
                "Model",
                "Hit Rate @ 5",
                "Hit Rate @ 10"
            ]

            if not all(x in results.columns for x in required):

                st.error("Missing required columns in model_comparison.csv.")

            else:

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

                st.divider()

                st.subheader("Complete Model Comparison")

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()

                st.subheader("Hit Rate @ 5")

                st.bar_chart(
                    results.set_index("Model")["Hit Rate @ 5"],
                    color="#7565E8"
                )

                st.subheader("Hit Rate @ 10")

                st.bar_chart(
                    results.set_index("Model")["Hit Rate @ 10"],
                    color="#9A85F3"
                )

                st.divider()

                precision_path = Path(__file__).parent / "precision_comparison.csv"

                if precision_path.exists():

                    st.subheader("Precision and Recall @ K")

                    st.write(
                        "Precision: share of recommendations that were hidden purchases. "
                        "Recall: share of hidden purchases that were found. "
                        "3 purchases are hidden per customer."
                    )

                    st.dataframe(
                        pd.read_csv(precision_path).round(2),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.divider()

                st.subheader("Understanding the Models")

                c1, c2 = st.columns(2)

                with c1:

                    with st.container(border=True):

                        st.markdown("### 🛍️ Collaborative Filtering")

                        st.write(
                            "Recommends products based on similarities "
                            "in customer purchasing behaviour."
                        )

                with c2:

                    with st.container(border=True):

                        st.markdown("### 🧠 Matrix Factorization")

                        st.write(
                            "Discovers hidden relationships between "
                            "customers and products using latent factors."
                        )

                st.caption(
                    "Evaluation uses the same train-test split "
                    "for all models, with one hidden purchase "
                    "for each of 1,000 customers."
                )

        except Exception as e:

            st.error("Unable to display model analytics.")

            st.exception(e)

    else:

        st.warning(
            "Model comparison file not found. "
            "Run python evaluate_models.py first."
        )


# =====================================================
# 11. FOOTER
# =====================================================

render_html("""
<div class="footer">

    <h3>🛍️ ShopSense</h3>

    <p>
        E-commerce Product Recommendation System
    </p>

    <p>
        Built using Python | Streamlit | Pandas | Scikit-learn
    </p>

    <p>
        Powered by Collaborative Filtering and Matrix Factorization
    </p>

    <p style="font-size:12px;">
        © 2026 ShopSense | Product Intelligence Platform
    </p>

</div>
""")
