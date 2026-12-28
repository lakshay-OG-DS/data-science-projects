# Salary Prediction

## Problem

Classify whether annual income is above $50,000 using census attributes.

## Dataset

The notebook cites the [UCI Adult / Census Income dataset](https://archive.ics.uci.edu/ml/datasets/Census+Income) and reports 32,561 records: 24,720 at or below $50K and 7,841 above $50K. It expects `salary.csv`, which is not included.

## Methodology

The notebook one-hot encodes census features and trains a depth-10 `DecisionTreeClassifier`. Evaluation uses an 80/20 random split with `random_state=42`. The Streamlit app loads `model.joblib` and `model_features.joblib`.

## Evaluation

The notebook reports **85.95% accuracy**, **76.75% precision**, **59.90% recall**, and **67.29% F1** for the above-$50K class.

## Limitations

The model misses about 40% of above-$50K cases at the reported threshold. Results are from one split and the data represents a historical U.S. census, not current salaries or other populations. The source CSV is absent. The app supplies a fixed `fnlwgt` value rather than asking for it, and its predictions should not be used for employment or credit decisions.
