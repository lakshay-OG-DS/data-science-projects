# House Price Prediction

## Problem

Estimate Washington State house prices from property characteristics and city.

## Dataset

The notebook cites the [Kaggle House Price Prediction dataset](https://www.kaggle.com/datasets/debayank2024/house-price-prediction), reports 4,600 sales, and expects `modified_data.csv`. The CSV is not included. The bundled `house.db` contains 4,290 rows; the notebook does not explain the 310-row discrepancy.

## Methodology

The notebook compares a property-only linear regression with a model that removes zero-price rows and adds one-hot encoded city. Both models predict `log1p(price)` and transform predictions back with `expm1`. Evaluation uses an 80/20 random split with `random_state=42`. The Streamlit app loads `house_model.pkl`.

## Evaluation

For the city-enhanced model, the notebook reports **R² = 0.693**, **MAE = $103,909**, and **RMSE = $164,482**. Its earlier property-only result is much weaker (**R² = 0.051**, **MAE = $191,941**).

## Limitations

The final MAE is still large for an individual price estimate. Results use one random split, with no geographic or time-based external test. The notebook does not save the evaluated estimator, so it cannot be confirmed that `house_model.pkl` is the exact model behind the reported score. The source CSV is absent, and dependency/model versions are not pinned. This is an educational estimate, not a real-estate valuation.

## Deployment

The Streamlit app, `Procfile`, and project `requirements.txt` are colocated. Configure the deployment root as this directory; the Procfile starts `app.py` on the platform-provided port.
