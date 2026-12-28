# Sales Order Analysis

## Problem

Explore order volume, product prices, profit, shipping time, payment method, and customer satisfaction across regions and cities.

## Dataset

The notebook expects `retail_sales_dataset.csv`, with order, customer, product, regional, shipping, payment, and satisfaction fields. It does not cite an upstream source, and the CSV is not included.

## Methodology

The notebook cleans and summarizes the data with Pandas, uses SQL queries for grouped comparisons, and visualizes distributions and numeric relationships. It does not train a predictive model.

## Evaluation and findings

There is no predictive evaluation. Notebook findings include: the South has the most orders; UPI is the most frequent payment method; clothing is the most purchased category; Bhopal has the highest reported average product price (₹12,228.79); and shipping time shows no clear relationship with customer satisfaction in the presented analysis.

## Limitations

These are descriptive findings, not causal or statistically tested conclusions. The notebook does not document the dataset provenance or a formal uncertainty analysis, and its source CSV is absent, so the reported results cannot be reproduced from this repository alone.
