# Project Progress Report
## E-commerce Product Recommendation System

### 1. Completed Work

- Restarted and re-executed the project notebook.
- Loaded and cleaned the Online Retail dataset.
- Generated the customer-product purchase matrix.
- Implemented Item-Based Collaborative Filtering using cosine similarity.
- Refactored recommendation logic into `src/recommender.py`.
- Implemented personalised customer recommendations.
- Implemented similar-product recommendations.
- Added Truncated SVD Matrix Factorization.
- Implemented a popularity-based baseline.
- Added leave-one-out model evaluation.
- Evaluated all three models using the same train-test split.
- Evaluated 1,000 customers.
- Integrated both recommendation models into the Streamlit application.
- Added interactive model selection.
- Added model comparison charts and results.
- Created automated tests (3 passed).
- Updated project documentation and README.

### 2. Model Evaluation Results

Evaluation metric: Hit Rate @ K

| Model | Hit Rate @ 5 | Hit Rate @ 10 |
|---|---:|---:|
| Popularity Baseline | 1.7% | 3.6% |
| Item-Based Collaborative Filtering | 12.2% | 16.3% |
| SVD Matrix Factorization | 11.7% | 18.3% |

**Observations:**
- Item-Based Collaborative Filtering performed best at Hit Rate @ 5.
- SVD achieved the highest Hit Rate @ 10.
- Both recommendation models outperformed the popularity baseline.

### 3. Challenges

- The dataset does not contain explicit product ratings, so purchase history was used as implicit feedback.
- Building the product similarity matrix requires computational time.
- Caching was implemented in Streamlit to avoid rebuilding the models on every interaction.
- Recommendation performance depends on customer purchase history.
- New customers and products may experience cold-start limitations.

### 4. Current Project Status

The core recommendation system, evaluation pipeline and