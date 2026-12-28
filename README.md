# Data Science Projects

A portfolio of exploratory analyses and supervised-learning projects. **EDA** projects describe patterns in a dataset; **predictive modeling** projects train a model to estimate a target. A few modeling projects also include EDA.

The result snapshots below are reported by the notebooks; they have not all been independently rerun. Most source CSVs are not included, so a metric is not a guarantee of reproducibility or production performance. Each project README records its data, method, evaluation, and limitations.

## Exploratory data analysis

| Project | Question and snapshot | Type |
| --- | --- | --- |
| [Student Sleep Analysis](./02_student_sleep_analysis/) | How sleep, screen time, stress, and burnout vary in 3,000 student records. The notebook counts 212 students sleeping under six hours. | EDA |
| [Sales Order Analysis](./03_sales_order_analysis/) | Where orders and profit concentrate. The South has the most orders; UPI is the most common payment method. | EDA |
| [AI Tools Analysis](./10_ai_tools_analysis/) | How AI-tool use relates to health and lifestyle measures. Mean health score rises from 64 to 71 in the dataset, but this is not evidence that AI caused the change. | EDA |

## Predictive modeling (with varying amounts of EDA)

| Project | Target and method | Notebook-reported evaluation |
| --- | --- | --- |
| [Student Score Prediction](./01_student_score_prediction/) | Exam score; linear regression using study time, sleep, attendance, and previous grade. | R² **0.618** on one 80/20 holdout split. |
| [House Price Prediction](./04_house_price_prediction/) | House price; log-target linear regression with property features and one-hot city. | R² **0.693**, MAE **$103,909**, RMSE **$164,482** on one 80/20 split. |
| [Diabetes Prediction](./05_diabetes_prediction/) | Three diabetes-status classes; random forest using four clinical measurements. | Accuracy **90.4%** on one 80/20 split; the majority class alone is about **85.8%**. |
| [Salary Prediction](./06_salary_prediction/) | Census income above $50K; depth-10 decision tree. | Accuracy **86.0%**; high-income precision **76.8%**, recall **59.9%** on one 80/20 split. |
| [Telco Customer Churn](./07_telco_churn_prediction/) | Churn; XGBoost using five customer features. | Accuracy **77.3%**; churn recall **48%** on one stratified 80/20 split. |
| [EV Purchase Prediction](./08_ev_car_sales_analysis/) | EV purchase intent; class-weighted decision tree with grid search. | ROC-AUC **0.880**, buyer recall **84.4%**, buyer precision **43%** on one holdout split. |
| [Genshin Rarity Prediction](./09_genshin_rarity_prediction/) | Character rarity; decision tree using character attributes and stats. | Accuracy **85.7%** on one holdout; mean 5-fold accuracy **92.3%**. The dataset contains only 103 characters. |

## Technical notes

- Metrics are copied from notebook outputs, with the split and class-specific results shown where available. Most projects use a single random holdout; scores should be treated as exploratory.
- Raw datasets are generally not checked in. Dataset names and source links, when available, are documented per project.
- Some notebook scores are not verifiably tied to the deployed pickle: the House and Diabetes notebooks do not save their evaluated estimators, and the Genshin app artifact is separate from the notebook model. See those project READMEs.
- In the diabetes app, both prediabetes and diabetes are displayed as “Diabetes”; its UI does not preserve all three model classes.
- Both Genshin app entry points use `impact.pkl`; `genshin_model.pkl` is a legacy artifact not used by the apps.
- The Student Score notebook reports an R² result but no class of error metric such as MAE. The Diabetes notebook reports MAE/RMSE for categorical labels; those values are not meaningful as clinical error measures.
- Evaluation does not establish causality, fairness, calibration, or performance on new populations.

## Deployment and setup

The House Price app's `Procfile` and deployment dependencies are kept in its project directory. Set the deployment root to `04_house_price_prediction/` to run it. The root `requirements.txt` is for the shared development environment; `.devcontainer/` is repository-wide.

Create an environment and install shared dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run a Streamlit app from its project directory so relative model paths resolve:

```bash
cd 04_house_price_prediction && streamlit run app.py
cd 05_diabetes_prediction && streamlit run app.py
cd 06_salary_prediction && streamlit run app.py
cd 07_telco_churn_prediction && streamlit run app.py
cd 08_ev_car_sales_analysis && streamlit run app.py
cd 09_genshin_rarity_prediction && streamlit run impact.py
```
