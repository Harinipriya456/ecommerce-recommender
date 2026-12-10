# E-commerce Product Recommender

Item-based collaborative filtering recommender built on the Online Retail dataset.

## Dataset
Online Retail dataset from Kaggle. Download `online_retail.csv` and place it in the `data/` folder.

## Approach
1. Cleaned the data: removed rows with no CustomerID, cancelled orders, invalid prices and duplicates
2. Built a customer x product purchase matrix (1 = bought, 0 = not bought)
3. Computed product similarity using cosine similarity
4. `recommend()` returns products similar to a given product

## How to run
pip install pandas numpy scikit-learn jupyter
Open `notebooks/01_exploration.ipynb` and run all cells.

## Next steps
- Evaluate with precision@k
- Hybrid model using product descriptions
- Streamlit demo

## Results
Hit rate@10 on 474 customers: model 20.89% vs popularity baseline 3.16%.

## Run the app
pip install -r requirements.txt
streamlit run app.py