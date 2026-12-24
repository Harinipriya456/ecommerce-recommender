# E-commerce Product Recommendation System

An intelligent e-commerce product recommendation system built using Python and the Online Retail dataset. The project uses collaborative filtering and matrix factorization techniques to generate personalised product recommendations based on customer purchasing behaviour.

## 1. Project Overview

This project recommends products that customers may be interested in based on their previous purchases.

Since the dataset does not contain explicit product ratings, purchase history is used as implicit feedback.

The application provides three recommendation approaches:

- Popularity-Based Recommendation
- Item-Based Collaborative Filtering
- Matrix Factorization using Truncated SVD

An interactive Streamlit dashboard allows users to explore similar products, generate personalised recommendations and compare model performance.

## 2. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Pytest

## 3. Dataset

**Online Retail Dataset**

The dataset contains transaction information, including customer IDs, product descriptions, quantities, invoice details and prices.

Place the downloaded dataset at:

`data/Online_Retail.csv`

The dataset is not included in the GitHub repository because of its size.

### Data Preprocessing

- Removed records with missing customer IDs.
- Removed cancelled transactions.
- Removed invalid quantities and prices.
- Removed duplicate records.
- Prepared customer and product identifiers.
- Generated a customer-product purchase matrix.

## 4. Recommendation Algorithms

### 4.1 Item-Based Collaborative Filtering

- Creates a customer-product purchase matrix.
- Calculates product similarity using cosine similarity.
- Identifies products frequently purchased together.
- Generates recommendations based on similar products.
- Excludes products already purchased by the customer.

### 4.2 Matrix Factorization using Truncated SVD

- Decomposes the customer-product matrix into latent factors.
- Identifies hidden relationships between customers and products.
- Generates customer-product recommendation scores.
- Recommends products that customers have not previously purchased.

### 4.3 Popularity-Based Baseline

Uses frequently purchased products to establish a baseline for evaluating recommendation performance.

## 5. Model Evaluation

The project uses a leave-one-out evaluation strategy.

One purchase is hidden for each selected customer. The models attempt to recommend the hidden product using the remaining purchase history.

**Evaluation configuration:**
- Customers evaluated: 1,000
- Hidden purchases: One per selected customer
- Evaluation metric: Hit Rate @ K
- Models