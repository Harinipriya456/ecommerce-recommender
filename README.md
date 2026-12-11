# E-commerce Product Recommender

Item-based collaborative filtering recommender built on the Online Retail dataset, with a Streamlit demo app.

## Dataset
Online Retail dataset from Kaggle. Download `online_retail.csv` and place it at `data/online_retail.csv` (the file is git-ignored because of its size).

The dataset has no ratings, so purchases are used as implicit feedback.

## Approach
1. Clean the data: remove rows with no CustomerID, cancelled orders, invalid quantities and prices, and duplicates
2. Build a customer x product purchase matrix (1 = bought, 0 = not bought)
3. Compute product similarity with cosine similarity
4. `similar_products()` finds products often bought by the same customers
5. `recommend_for_customer()` suggests products a customer has not bought yet, based on what they have bought

## Results
Hit rate@10 with a fair train/test split: one purchase hidden per customer (1,000 customers), similarity built on training data only.

| Model | Hit rate@10 |
|---|---|
| Popularity baseline | 3.60% |
| Item-based collaborative filtering | 16.30% |

## Project structure
```
app.py                  Streamlit demo
src/recommender.py      Cleaning, matrix, similarity, recommendations
src/evaluate.py         Train/test split and hit rate@k
tests/                  Unit tests
notebooks/              Exploration and evaluation
```

## Setup
```
pip install -r requirements.txt
python -m streamlit run app.py
python -m pytest
```

## Limitations
- No ratings in the data, so purchases are treated as implicit feedback
- Customers with very few purchases get less reliable recommendations (cold start)
- Products with no purchase history cannot be recommended

## Next steps
- Add matrix factorization and compare it with item-based CF
- Hybrid model using product descriptions for new products
- Deploy the app online