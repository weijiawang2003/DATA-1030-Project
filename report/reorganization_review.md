# Repository organization review

Prepared for review from `origin/main` at commit `8d21731` (`Update code`). The changes were held locally for review before approval to publish. The preparation branch is `review/repository-layout`.

## Requested layout

| Root entry | Purpose |
| --- | --- |
| `data/` | All original raw and processed weather data, including the Forecast API snapshot. |
| `figures/` | All original saved figures: EDA and the two Polynomial Lasso studies. |
| `results/` | Predictions, fitted models, validation scores, coefficients, SHAP/permutation tables, and metadata. |
| `report/` | Existing report PDF, report-source bookmark, English supporting documentation, and this review. |
| `src/` | All Python files and notebooks, tests, environment definitions, and configuration. |
| `.gitignore` | Local environments, caches, generated intermediate files, and editor artifacts. |
| `LICENSE` | Original license, unchanged. |
| `README.md` | Existing README retained, with organization, setup paths, and status updated. |

## Key moves

| Previous location | New location |
| --- | --- |
| `team_project_bill/data/` | `data/processed/` |
| `team_project_bill/figures/` | `figures/` |
| Main, updated-main, regressor, and SVR notebooks | `src/notebooks/regression/` |
| Classifier and XGBoost notebooks | `src/notebooks/classification/` |
| `team_project_bill/src/regression/` | `src/notebooks/regression/fragments/` |
| EDA Python helpers and `Report.py` | `src/eda/` |
| `regression_poly_lasso/` source code and notebooks | `src/regression_experiments/` |
| Historical Polynomial Lasso output tables/models | `results/poly_lasso/` |
| Forecast Polynomial Lasso output tables/models | `results/forecast_poly_lasso/` |
| Polynomial Lasso saved figures | `figures/poly_lasso/` and `figures/forecast_poly_lasso/` |
| Forecast snapshot files | `data/forecast_poly_lasso/` |
| Input-experiment validation scores | `results/regression_experiments/validation_folds.csv` |
| Environment/package files | `src/environment/` |
| Root configuration | `src/config/config.json` |
| Earlier prototype tests | `src/tests/legacy/` |

The complete per-file map, including original SHA-256 checksums, is in [file_moves.csv](../results/reorganization/file_moves.csv). All 513 source-commit files are accounted for. All 34 notebooks retain their original saved outputs.

## Path and language updates

- Notebook setup cells locate the repository root from the root or their own containing folder.
- CSV, model, score, and figure paths point to their new top-level folders.
- The SVR notebook's hardcoded Windows CSV path is replaced with the shared repository data path.
- The legacy EDA script's malformed CSV filename expression was corrected while updating paths; its calculations were not changed.
- Existing Chinese notebook narrative was translated to English. This is an organization/language update, not a new model run or validation of every inherited scientific interpretation.
- The existing README sections are retained; organization and setup commands are updated.
- Package declarations now include the additional imports already used by the notebooks. Original recorded version pins remain unchanged.
- Historical provenance records retain their original paths where those paths identify the source commit rather than a runtime dependency.

## Verification

- All eight current offline feature tests pass.
- All Python source files parse successfully; notebook code cells were checked for Python syntax where applicable.
- No broken local Markdown links were found.
- No saved CSV, figure, PDF, model, or source bookmark changed content during the moves.
- Both Polynomial Lasso notebook startup cells load their relocated data and saved models successfully. Recomputed predictions from those saved models match the original saved test predictions within 1e-8.
- All three input-exploration notebooks load their inputs successfully from their containing folders.
- Editable installation from `src/environment/` succeeds; the CLI `plan` stage reads the relocated configuration successfully.
- Checks used Python 3.12 and the existing artifact-compatible numerical environment. The separately recorded Conda environment was not recreated, and all expensive model-training notebooks were not rerun.
- Legacy prototype tests depend on retired interfaces and remain documented separately; they were preserved rather than presented as current passing tests.

## Missing submission item

The source commit contains `report/Report.pdf` but no final-presentation PDF. Add the final slides PDF to `report/` before submission. No external slide export was added because this reorganization uses only the current repository files.

## Review files

- [Existing README with updated locations](../README.md)
- [Historical Polynomial Lasso notebook](../src/regression_experiments/poly_lasso/Poly_Lasso_Regression.ipynb)
- [Latest updated main notebook](../src/notebooks/regression/updatemain2.ipynb)
- [Latest SVR notebook](../src/notebooks/regression/SVR_Regressor.ipynb)

The original local checkout and its unpushed December 7 work are separate and unchanged. They were not silently merged into this review of the current remote repository.
