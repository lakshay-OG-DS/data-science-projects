# Student Sleep Analysis

## Problem

Describe how student sleep relates to screen time, study habits, stress, and burnout. This is exploratory analysis, not a sleep-outcome prediction model.

## Dataset

The notebook expects `student_sleep_mental_health_2026.csv` and reports 3,000 student records. Variables include age, gender, education level, average sleep, screen/social-media time, study, exercise, stress, burnout, and sleep-app use. No upstream source is cited and the CSV is not included.

## Methodology

The notebook loads the data with Pandas, writes it to SQLite for queries, and uses summary statistics, grouped queries, plots, and correlations.

## Evaluation and findings

There is no model evaluation. The notebook counts **212** students with under six hours of sleep and reports **2,039** students marked as experiencing burnout. It also reports 1,972 sleep-app users and 1,028 non-users; these counts do not measure whether an app caused a change in sleep.

## Limitations

The analysis is descriptive: associations cannot establish that screen time, stress, or sleep apps cause a particular outcome. The dataset source and survey methodology are not documented, and the CSV is absent, so results cannot be reproduced here.
