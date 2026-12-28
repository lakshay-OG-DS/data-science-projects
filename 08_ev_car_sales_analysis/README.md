# EV Purchase Prediction

## Problem

Estimate whether a customer will buy an electric vehicle, alongside exploratory analysis of adoption patterns.

## Dataset

The notebook cites the [Kaggle Playground Series S6E9 data](https://www.kaggle.com/competitions/playground-series-s6e9/data), with `Will_Buy_EV` as the target. The competition CSV files are not included.

## Methodology

The notebook uses annual income, charging stations near home and work, and environmental concern. It tunes a class-weighted `DecisionTreeClassifier` with 5-fold `GridSearchCV` on an 80% training split, then evaluates on the remaining 20%. The fitted model is saved as `ev_model.pkl`; `app.py` is a Streamlit prediction interface, not the training script.

## Evaluation

The notebook reports **ROC-AUC = 0.880**, **accuracy = 77.57%**, and for EV buyers **recall = 84.38%**, **precision = 43%**, and **F1 = 0.566**. The low precision means many predicted buyers are false positives.

## Limitations

The model uses only four features and is evaluated on one random holdout from the competition data. High buyer recall comes with low precision. The competition data is described as inspired/synthetic, and neither its CSVs nor a standalone reproducible training script is present.
