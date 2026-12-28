# AI Tools and Health Analysis

## Problem

Explore how AI-tool use relates to health scores, exercise, lifestyle, and risk categories.

## Dataset

The notebook expects `AI_Impact_on_Health_Dataset_5000_Enhanced.csv` and describes 5,000 records with age, BMI, AI usage, and before/after health measures. It does not cite an upstream source, and the CSV is not included.

## Methodology

The notebook checks data quality, then uses Pandas, SQL, summary statistics, plots, and correlations. It does not train a predictive model.

## Evaluation and findings

There is no predictive evaluation. The notebook reports mean health scores of **64 before** and **71 after** AI use, and **968 people (19.36%)** with a decline. Diagnostic Assistant, Telemedicine, and Fitness Tracker have similar reported weekly usage.

## Limitations

Before/after averages without a documented control group or study design cannot establish that AI caused the change. The notebook flags negative values and a BMI minimum of 10 as needing investigation. Dataset provenance and collection methodology are not documented, and the CSV is absent.
