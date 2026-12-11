# Polynomial Lasso regression

Open **Poly_Lasso_Regression.ipynb** for the executed regression analysis and interpretation.

This work follows Bill's seven-day historical-data regression setup at repository commit a924195. It uses data/processed/BROWN-2006-2025.csv and the existing ERA5 Archive API provenance. The final model uses degree 2 and alpha 0.1 selected in Bill's original temporal-validation comparison.

## Results from the executed run

- Mean five-fold validation RMSE is 2.6165°C.
- Test RMSE is 2.4530°C, MAE is 1.8870°C, and R² is 0.9208.
- The test set contains 1,387 dates from March 17, 2021 through January 1, 2025.
- The model retains 72 of 9,044 polynomial terms.
- The seven-day temperature-only linear baseline has test RMSE 3.0352°C.
- Winter has the largest seasonal RMSE, 3.1336°C. Summer has the smallest, 1.8819°C.

## Files

- Poly_Lasso_Regression.ipynb contains saved tables, figures and explanations.
- analysis.py reproduces data construction, fitting, evaluation and interpretation.
- results/poly_lasso/validation.csv records each temporal validation fold.
- results/poly_lasso/metrics.csv and predictions.csv record train and test performance.
- results/poly_lasso/coefficients.csv contains all polynomial terms, including zero coefficients.
- results/poly_lasso/retained_terms.csv contains the nonzero terms.
- results/poly_lasso/permutation_importance.csv contains five-repeat grouped importance using training-only correlation groups, weather fields and lag days.
- results/poly_lasso/shap_values.csv and shap_importance.csv contain exact interventional SHAP contributions for the fitted quadratic function using the empirical training background.
- results/poly_lasso/local_explanations.csv and largest_test_errors.csv support individual-date review.
- results/poly_lasso/errors_by_season.csv and errors_by_temperature.csv contain subgroup results.
- figures/poly_lasso/ contains all 15 PNGs embedded in the notebook.
- results/poly_lasso/model.joblib stores fitted model state. Load it as shown in the notebook.
- results/poly_lasso/run_metadata.json records the source hash, versions, parameters, sample counts and solver settings.

## Reproduce

From the repository root, run:

    python src/regression_experiments/poly_lasso/analysis.py

Then run the notebook cells to refresh the figures and interpretation tables. The notebook also offers RUN_ANALYSIS for the same workflow. RETUNE_ALPHA or the command-line --tune option repeats Bill's ten-alpha search using only the development-set folds. The supplied run uses Bill's selected alpha 0.1.

Continuous predictors are standardized and binary past weather codes pass through before the quadratic expansion. Polynomial columns are standardized again. The active-set Lasso solver checks excluded-term optimality and uses a tighter tolerance than Bill's notebook. This and package versions can change the last decimals and the count of retained terms. The notebook verifies compact inference against the full polynomial design and checks that SHAP values sum back to every test prediction.

Test permutation and SHAP analysis explain the fitted model on the existing held-out historical dates. Bill's original work has already inspected this test period. Empirical interventional SHAP allows dependent background features to be marginalized together, but fixed and background weather values can still form unusual combinations. Coefficients and importance describe predictive associations.
