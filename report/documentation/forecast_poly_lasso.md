# Polynomial Lasso: Forecast API experiment

Open `Poly_Lasso_Forecast_API.ipynb` for executed results, tables, plots and interpretation. This separate experiment calls only `https://api.open-meteo.com/v1/forecast` for 92 completed past days. All 19 original daily fields and units are retained. Seven-day inputs, chronological 80/20 split, five expanding validation folds, degree-two standardized polynomial Lasso and Bill’s ten-alpha search grid are used. Alpha is selected anew using validation only.

The target is API-modeled next-day temperature, not independent observed weather. The small test window cannot establish year-round skill or be directly compared with the multi-year ERA5 results. Missing seasons are not fabricated. Rain definitions and best-match model/grid differ from ERA5. The original `poly_lasso` folder is unchanged.

`data/forecast_poly_lasso/` contains the exact response, daily CSV and request/units/time/hash metadata. `results/forecast_poly_lasso/` contains model, tuning, predictions, coefficients, grouped error/importance/SHAP tables ; figures are in `figures/forecast_poly_lasso/`. `forecast_analysis.py` reproduces fitting and interpretation. From the repository root, run `python src/regression_experiments/forecast_poly_lasso/forecast_analysis.py --tune` to use the frozen data, or add `--refresh` to replace the snapshot and recompute. Open and run the notebook afterward to regenerate all plots. Dependencies: numpy, pandas, scipy, scikit-learn, matplotlib, joblib, requests, threadpoolctl, IPython, nbformat.

Documentation: https://open-meteo.com/en/docs ; https://open-meteo.com/en/docs/historical-weather-api ; https://open-meteo.com/en/docs/historical-forecast-api . Only the Forecast endpoint is requested.

Solver: LARS initialization followed by randomized coordinate descent (seed 0, tol 1e-6, up to 1,000,000 iterations), with active and excluded KKT residual checks at 1e-4. LARS convergence warnings concern initialization only; the final solution must pass the checks.

## Saved run

Snapshot: 2026-09-03–2026-12-03, 92 completed days; 68 training targets (2026-09-10–2026-11-16), 17 test targets (2026-11-17–2026-12-03). Validation selected alpha=1.0, the upper boundary of Bill’s original grid; the optimum beyond that grid is untested. Eleven polynomial terms retained.

| Test model | RMSE °C | MAE °C | R² |
|---|---:|---:|---:|
| Polynomial Lasso | 4.0591 | 3.0808 | -0.3908 |
| Temperature-only linear | 3.3265 | 2.5157 | 0.0659 |
| Yesterday temperature | 3.8295 | 3.1235 | -0.2379 |

The polynomial Lasso does not outperform these baselines in this run. Its mean prediction bias is +2.3700°C. The negative R² means it performs worse than a constant equal to this test sample’s mean; that retrospective reference is not a deployable baseline. These scores describe agreement with API-modeled temperature, not weather-station accuracy.
