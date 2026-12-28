# Genshin Rarity Prediction

## Problem

Explore character roster and banner patterns, and classify four-star versus five-star character rarity.

## Dataset

The notebook cites the [Genshin Impact dataset on Kaggle](https://www.kaggle.com/datasets/bisheshkhanalcs26/genshin-impact). It combines character attributes with aggregate pull and constellation information. The notebook reports 103 characters (58 five-star and 45 four-star); `genshin_impact.csv` is not included.

## Methodology

The notebook one-hot encodes element, region, and role, then trains a `DecisionTreeClassifier` with `max_depth=12`, `min_samples_split=5`, and `min_samples_leaf=4`. It uses an 80/20 random split (`random_state=42`) and 5-fold cross-validation. Both Streamlit entry points load the bundled `impact.pkl` model and feature list.

## Evaluation

Notebook outputs report **85.7% holdout accuracy** and **92.3% mean 5-fold accuracy**. The final takeaway in the notebook reports the cross-validation result; it should not be interpreted as a guaranteed real-world score.

## Limitations

The dataset is very small, so both holdout and cross-validation scores are high-variance. No per-class metrics or independent test set are reported. Banner counts and pull-derived attributes may encode popularity or release history rather than intrinsic rarity. The CSV is absent, so the reported metrics cannot be reproduced here. The notebook does not save its evaluated estimator, so the apps' `impact.pkl` cannot be confirmed to match those results. The legacy `genshin_model.pkl` artifact is not loaded by either app.
