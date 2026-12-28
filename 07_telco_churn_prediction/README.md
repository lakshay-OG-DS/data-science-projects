# Telco Customer Churn

## Problem

Estimate whether a telecommunications customer will churn.

## Dataset

The notebook cites the [IBM Telco Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset), described as 7,043 California customer records with 33 variables. The raw dataset is not included.

## Methodology

The notebook selects gender, tenure, online security, tech support, and monthly charges; one-hot encodes categorical features; and fits an `XGBClassifier`. It uses a stratified 80/20 split with `random_state=42`. The app loads the saved model and feature order from `telco_churn_model.joblib`.

## Evaluation

The notebook reports **77.3% accuracy**. For churn, it reports **48% recall** and **0.53 F1**; the model misses slightly more than half of churn cases in that test split.

## Limitations

Only five of the dataset's 33 variables are used. Evaluation is a single holdout, and churn recall is modest. No calibration, cost-sensitive threshold analysis, or external validation is reported. The raw dataset and exact pinned package versions are absent.

## Dependencies

Install this project's `requirements.txt` or the repository-level requirements before running `app.py` from this directory.
