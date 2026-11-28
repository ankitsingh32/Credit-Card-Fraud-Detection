# Credit Card Fraud Detection

A Python machine-learning project for classifying legitimate and fraudulent transactions in the Kaggle credit-card dataset.

## Dataset

The project README describes the dataset as 284,807 European card transactions from September 2013, with 492 fraudulent records and 30 anonymized features. The repository includes creditcard.csv; Git LFS may be required to retrieve the full data file.

## What the project covers

- Preprocessing and feature scaling
- Experiments with Logistic Regression, Decision Tree, Random Forest, and optional XGBoost
- Evaluation with precision, recall, F1, confusion matrix, and ROC-AUC

For an imbalanced dataset, accuracy alone can be misleading. Review precision and recall in the scripts when comparing models.

## Run locally

    git clone https://github.com/ankitsingh32/Credit-Card-Fraud-Detection.git
    cd Credit-Card-Fraud-Detection
    git lfs pull
    python -m venv .venv

Activate the environment, then install dependencies and run a model script:

    python -m pip install pandas numpy scikit-learn matplotlib seaborn xgboost
    python "Credit Card Fraud Detection model 1.py"

The scripts may use different dependencies; check the imports in the selected script before running it.
