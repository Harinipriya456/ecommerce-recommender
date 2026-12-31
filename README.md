# ShopSense: E-commerce Product Recommendation System

ShopSense is a product recommendation system built with Python and the Online Retail dataset. It uses collaborative filtering and matrix factorization to recommend products based on customer purchasing behaviour.

## 1. Project Overview

This project recommends products that customers may be interested in, based on their previous purchases. The dataset has no explicit product ratings, so purchase history is used as implicit feedback.

Three recommendation approaches are compared:

- Popularity-Based Recommendation (evaluation baseline)
- Item-Based Collaborative Filtering
- Matrix Factorization using Truncated SVD
- Hybrid of item-based filtering and SVD

The Streamlit dashboard offers item-based collaborative filtering, SVD and a hybrid for generating recommendations.

## 2. Application Features

| Page | What it does |
|---|---|
| Dashboard | Shows customer, product and transaction counts and a dataset preview |
| Similar Products | Searches by description or code and finds 3 to 10 products similar to a selected product |
| Customer Insights | Shows purchase history and recommends products using any of the three models; shows best sellers for new customers |
| Model Analytics | Compares Hit Rate @ 5 and Hit Rate @ 10 across models |

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- FastAPI, Uvicorn and Requests
- Matplotlib
- Pytest

## 4. Project Structure

```text
ecommerce-recommender/
├── app.py                  # Streamlit dashboard
├── api.py                  # FastAPI backend
├── evaluate_models.py      # Model evaluation
├── model_comparison.csv    # Evaluation results
├── visualize_results.py    # Result charts
├── requirements.txt
├── PROGRESS.md
├── notebooks/              # Data exploration
├── tests/                  # Unit tests
├── data/
│   └── Online_Retail.csv   # Not included in the repository
└── src/
    ├── recommender.py      # Data cleaning and recommendation logic
    └── evaluate.py         # Train-test split and Hit Rate
```

## 5. Dataset

**Online Retail Dataset**

The dataset contains transaction information, including customer IDs, product descriptions, quantities, invoice details and prices.

Place the downloaded dataset at `data/Online_Retail.csv`. It is not included in the GitHub repository because of its size.

### Data Preprocessing

- Removed records with missing customer IDs.
- Removed cancelled transactions.
- Removed invalid quantities and prices.
- Removed duplicate records.
- Prepared customer and product identifiers.
- Generated a customer-product purchase matrix.

## 6. Installation and Usage

```bash
# Create and activate a virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Evaluate the models (creates model_comparison.csv)
python evaluate_models.py

# Terminal 1: start the API
python -m uvicorn api:app

# Terminal 2: start the dashboard
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Screenshots

### Similar Products
![Similar products](screenshots/01-similar-products.png)

### Customer Insights
![Customer recommendations](screenshots/02-customer-insights.png)

## API

The Streamlit dashboard gets its recommendations from a FastAPI backend (`api.py`). Interactive docs: `http://127.0.0.1:8000/docs`

| Endpoint | Returns |
|---|---|
| `GET /health` | API status |
| `GET /popular?n=5` | Best sellers for new customers |
| `GET /similar/{code}?n=5` | Similar products |
| `GET /customers/{id}/recommendations?model=hybrid&n=5` | Customer recommendations (`item`, `svd` or `hybrid`) |

`n` must be between 1 and 20 (otherwise 422). Unknown product codes or customer IDs return 404, and an unknown model returns 400.

## 7. Recommendation Algorithms

### 7.1 Item-Based Collaborative Filtering

- Creates a customer-product purchase matrix.
- Calculates product similarity using cosine similarity.
- Identifies products frequently purchased together.
- Generates recommendations based on similar products.
- Excludes products already purchased by the customer.

### 7.2 Matrix Factorization using Truncated SVD

- Decomposes the customer-product matrix into latent factors (up to 50 components in the app).
- Identifies hidden relationships between customers and products.
- Generates customer-product recommendation scores.
- Recommends products that customers have not previously purchased.

### 7.3 Popularity-Based Baseline

Uses frequently purchased products as a baseline for evaluating recommendation performance.

## 8. Model Evaluation

The project uses a leave-one-out strategy. One purchase is hidden for each selected customer, and each model tries to recommend it using the remaining purchase history.

- Customers evaluated: 1,000
- Hidden purchases: one per customer
- Metric: Hit Rate @ K (how often the hidden product appears in the top K recommendations)

### Results

| Model | Hit Rate @ 5 | Hit Rate @ 10 |
|---|---|---|
| Popularity Baseline | 1.7% | 3.6% |
| Item-Based Collaborative Filtering | 12.2% | 16.3% |
| Truncated SVD | 11.7% | 18.3% |
| Hybrid (Item + SVD) | 13.1% | 20.0% |

The hybrid scored highest at both K=5 and K=10 on this train-test split, and all three personalised models are well above the popularity baseline.

### Precision@K and Recall@K

A second test hides 3 purchases per customer and measures Precision@K (share of the top K that are hidden purchases) and Recall@K (share of the hidden purchases found in the top K). Running `python evaluate_models.py` saves the results to `precision_comparison.csv`, shown on the Model Analytics page.

### Hybrid Model

Each model's scores are scaled to 0-1 and averaged with equal weight. Run `python evaluate_models.py` to compare it with the other models.

### Precision and Recall Results

| Model | Precision @ 5 | Precision @ 10 | Recall @ 5 | Recall @ 10 |
|---|---|---|---|---|
| Popularity Baseline | 1.16% | 1.08% | 1.93% | 3.60% |
| Item-Based Collaborative Filtering | 5.98% | 4.22% | 9.97% | 14.07% |
| SVD Matrix Factorization | 6.92% | 5.22% | 11.53% | 17.40% |
| Hybrid (Item + SVD) | 7.32% | 5.48% | 12.20% | 18.27% |

## 9. Testing

```bash
python -m pytest
```

## 10. Limitations and Future Improvements

- New customers get popular products rather than personalised ones; new products with no purchases cannot be recommended.
- Recommendations are less reliable for customers with very few purchases.
- Possible improvements: a hybrid model using product descriptions, and tuning the hybrid weight on a separate validation split.