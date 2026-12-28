# Student Score Prediction

## Problem

Explore which student attributes are associated with final exam scores and estimate a score from study and attendance features.

## Dataset

The notebook expects `student_performance_dataset.csv` and reports 1,000 student records. It uses study time, sleep hours, attendance, previous grade, and final exam score. The CSV is not included and the notebook does not cite an upstream source.

## Methodology

The notebook combines SQL and Pandas summaries, plots, and a correlation analysis with a scikit-learn `LinearRegression`. The model uses sleep hours, study time, attendance percentage, and previous grade. It uses an 80/20 random train/test split with `random_state=777`.

## Evaluation

The notebook reports **R² = 0.618** on its test split. It also predicts approximately 99.95 for one example input. No MAE or RMSE is reported.

## Limitations

This is one unstratified random split, not cross-validation or external validation. R² alone does not show the typical score error, and the example prediction is near the top of the score range. The source CSV is absent, so the result cannot be reproduced from this repository alone. The notebook also emits a feature-name warning for its example prediction.
