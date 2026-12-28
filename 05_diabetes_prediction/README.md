# Diabetes Prediction

## Problem

Explore clinical measurements and classify records into non-diabetes, prediabetes, or Type 2 diabetes.

## Dataset

The notebook cites the [Real Diabetes Lab Results and Biomarkers dataset](https://www.kaggle.com/datasets/rahibvk/real-diabetes-lab-results-and-biomarkers-anti-pima) and reports 20,111 records. It expects `custom_multi_year_diabetes_dataset.csv`, which is not included. Target counts reported are 17,251 non-diabetes, 484 prediabetes, and 2,376 Type 2 diabetes.

## Methodology

After SQL/Pandas EDA, a `RandomForestClassifier` uses systolic blood pressure, diastolic blood pressure, HbA1c, and age. The notebook uses an 80/20 random split with `random_state=42`.

## Evaluation

The notebook reports **90.4% accuracy**. The majority class is about **85.8%** of the data, so accuracy alone provides limited evidence of minority-class performance. The notebook reports no per-class precision, recall, or confusion matrix.

## Limitations

The target is imbalanced, the split is not stratified, and no external validation is shown. MAE/RMSE on class labels are not clinically meaningful metrics. The notebook does not save the evaluated estimator, so it cannot be confirmed that `model.pkl` is the model behind the reported score. The app collapses prediabetes and Type 2 diabetes into the same “Diabetes” message. The notebook also reports implausible values, including diastolic blood pressure of zero. This model is not a diagnostic tool.
