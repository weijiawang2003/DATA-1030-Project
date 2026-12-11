# Support vector regression

The [standalone SVR notebook](../../src/notebooks/regression/SVR_Regressor.ipynb) reproduces the interpretation slides. It fits an RBF kernel with C = 100 and gamma = 0.001 to 5,547 development dates. On the following 1,387 dates, its RMSE was 2.489 °C, compared with 3.315 °C for yesterday's mean temperature. On December 26, 2022, the model predicted −4.35 °C and the observed mean was −4.02 °C.

`test_predictions.csv` and `test_metrics.csv` contain the refitted predictions and full-precision scores. `validation_grid.csv` and `permutation_groups.csv` retain the precision displayed in the original notebook. The seven plots in `figures/svr/` are its saved outputs. The fold chart shows validation and held-out test RMSE for each expanding training window.

The [regression model comparison](../regression_experiments/model_comparison.csv) used a wider SVR parameter grid in [updatemain.ipynb](../../src/notebooks/regression/updatemain.ipynb). Its selected SVR used C = 1,000 and gamma = 0.0001 and achieved a test RMSE of 2.482 °C.
