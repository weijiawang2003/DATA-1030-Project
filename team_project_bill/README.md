# SVR Weather Forecasting and Interpretability

This notebook predicts daily mean temperature in Providence, Rhode Island, using an RBF Support Vector Regressor (SVR) and historical weather observations from the BROWN-2006-2025 dataset.

## Repository layout

```text
team_project_bill/
├── data/
│   └── BROWN-2006-2025.csv
└── src/
    └── SVR_Regressor/
        ├── SVR_Regressor.ipynb
        └── README.md
```

## Setup and execution

Install the dependencies in your Python environment:

```bash
pip install numpy pandas matplotlib scikit-learn shap lime jupyter
```

Open `src/SVR_Regressor/SVR_Regressor.ipynb` in Jupyter and run all cells in order. Run from `src/SVR_Regressor/` and ensure the data-loading cell uses `pd.read_csv("../../data/BROWN-2006-2025.csv")`. If using a plain Python script instead, use the same working directory. KernelSHAP and repeated permutation importance may take considerable time.

## Methodology

- Construct seven lagged features for each of 19 weather variables (133 features).
- Use an 80/20 chronological train/test split and standardize continuous features within each fitted pipeline.
- Tune C and gamma using five-fold expanding-window time-series cross-validation.
- Evaluate the final model using RMSE and R² and compare against a persistence baseline (yesterday's mean temperature).

## Interpretability

- Individual permutation importance: shuffle each feature five times on 200 sampled test observations.
- Grouped permutation importance: jointly shuffle all seven lags of each weather variable.
- SHAP: global importance, dependence plots, waterfall and force plots; aggregate lag contributions by weather variable.
- LIME: local surrogate explanation for an individual prediction.
- Cross-validated interpretability: fit five separate SVR pipelines using the selected hyperparameters, evaluate individual and grouped permutation importance on up to 200 validation observations per fold, and summarize mean importance and standard deviation across folds. A heatmap displays grouped importance by fold. Within-fold shuffle variability is recorded separately.

## Original notebook results

| Metric | Result |
|---|---:|
| Best C | 100 |
| Best gamma | 0.001 |
| Mean CV RMSE | 2.713 °C |
| Test RMSE | 2.489 °C |
| Test R² | 0.9184 |
| Persistence baseline RMSE | 3.315 °C |

The original model reduced RMSE by approximately 24.9% relative to persistence. Yesterday's maximum temperature ranked highest individually; historical mean temperature ranked highest in grouped permutation importance. Daylight duration and relative humidity were the leading non-temperature variables.

The newly added CV interpretability section has not been executed yet; run it before reporting numerical fold-level findings.

## Limitations

This is one-day-ahead forecasting using observed historical weather, not date-only long-range forecasting. Correlated features and random shuffling can produce unrealistic combinations. Importance is model-specific and does not establish causality. Fold standard deviations are descriptive, not confidence intervals: training windows overlap and the same folds were used to select hyperparameters. The held-out test set is not used in the CV interpretability section.
