# Support Vector Regression — Next-Day Temperature Forecasting

DATA 1030 Final Project | Brown University  
Contributor: Guanxi Liu

## Overview

This component predicts next-day daily mean temperature in Providence, Rhode Island, using Support Vector Regression (SVR) with a nonlinear Radial Basis Function (RBF) kernel. It uses seven days of historical weather observations and evaluates predictive performance and feature importance.

## Dataset and preprocessing

- Dataset: `BROWN-2006-2025.csv`.
- Target: `temperature_2m_mean` (°C).
- Features: 19 weather variables, each with seven historical lags, producing 133 predictors.
- After lag construction: 6,934 observations.
- Chronological split: 5,547 training observations (80%) and 1,387 test observations (20%).
- Continuous predictors are standardized using `StandardScaler` inside the model pipeline. Weather codes are converted to binary indicators (`weather_code >= 51`) and passed through without scaling.
- Only past observations are used as predictors for each target date.

## Model methodology

The RBF SVR hyperparameters are tuned using five expanding-window temporal validation folds (`TimeSeriesSplit`).

| Hyperparameter | Search values | Selected value |
|---|---|---|
| `C` | 0.1, 1, 10, 100 | 100 |
| `gamma` | 0.001, 0.01, 0.1 | 0.001 |

The combination with the lowest mean validation RMSE is selected, and the final model is fitted on the full training set. Fold-specific test scores are reported for retrospective comparison only; they are not used for hyperparameter selection.

## Regression performance

The original model evaluation produced the following results (displayed to one decimal place; calculations retain full precision):

| Metric | Value |
|---|---:|
| Mean validation RMSE | 2.7 °C |
| Validation RMSE standard deviation | 0.2 °C |
| Training RMSE | 2.1 °C |
| Held-out test RMSE | 2.5 °C |
| Held-out test R² | 0.9 |
| Persistence baseline RMSE | 3.3 °C |
| RMSE reduction relative to persistence | 24.9% |

The persistence baseline predicts the next day's mean temperature using the previous day's mean temperature. The SVR captures seasonal temperature patterns and improves on this baseline. Actual-versus-predicted time-series and scatter plots illustrate prediction performance.

## Model interpretability

### Grouped permutation importance

A sample of 200 test observations is selected with `random_state=42`. All seven lags of each weather variable are jointly shuffled using the same row permutation. Each group is shuffled five times using `np.random.default_rng(42)`. Importance is measured as the mean increase in RMSE relative to the unshuffled sample, with error bars representing the standard deviation across repetitions.

Historical temperatures are the leading predictors, with daylight duration and relative humidity also providing useful predictive information.

### Global SHAP analysis

KernelSHAP explains the fitted SVR pipeline using 20 training observations as the background and 50 test observations for explanation. The global bar plot ranks individual lagged features by their mean absolute SHAP values.

### Local SHAP analysis

A SHAP waterfall plot explains the first observation in the sampled test set (December 26, 2022, with the original sampling settings). It shows how individual features move the prediction from the background expected value to the final predicted temperature. Negative contributions lower the prediction; positive contributions raise it. Contributions are model explanations, not causal effects.

## Reproducibility

The final KernelSHAP configuration, as specified for the final run, is:

```python
np.random.seed(21)
shap_values = explainer.shap_values(
    X_shap,
    nsamples=500,
    l1_reg="num_features(20)"
)
```

| Operation | Setting |
|---|---|
| Grouped permutation test sample | `random_state=42` |
| Grouped permutation shuffling | `np.random.default_rng(42)` |
| SHAP background sample | 20 observations, `random_state=42` |
| SHAP explanation sample | 50 observations, `random_state=42` |
| KernelSHAP random seed | 21 |
| KernelSHAP coalition sampling budget | 500 |
| KernelSHAP feature selection | `num_features(20)` |

The seed should be set immediately before the SHAP calculation. Fixed seeds improve repeatability with the same data, code and package versions. KernelSHAP remains an approximation; changing its seed or sampling budget can change individual contributions without changing the model prediction. The final seeded SHAP contribution values are not reported here because the final run's numerical output has not been supplied for verification.

## How to run

Install the required Python packages in your environment:

```bash
pip install numpy pandas matplotlib scikit-learn shap jupyter
```

Open the final SVR notebook (based on `SVR_Compiled_One_Decimal.ipynb`). Update the `pd.read_csv()` path to point to your local copy of `BROWN-2006-2025.csv`. Confirm that the KernelSHAP cell uses the final configuration above, then restart the kernel and run all cells in order. KernelSHAP may take longer than the other interpretation steps.

The notebook generates the hyperparameter tuning plot, temporal fold RMSE comparison, prediction time series, actual-versus-predicted scatter plot, grouped permutation importance plot, global SHAP bar plot, and local SHAP waterfall plot.

## Limitations

The model uses a fixed seven-day historical window and may have difficulty predicting sudden weather changes or extreme temperatures. Correlated weather predictors can share predictive importance, and KernelSHAP estimates depend on the background sample and approximation settings. Results describe performance on the specified chronological split rather than guaranteeing accuracy on future weather observations.
