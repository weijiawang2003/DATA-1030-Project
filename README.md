# Next-day weather at Brown University

Can the past week’s weather tell us whether tomorrow will be wet and how warm it will be? We forecast the probability of precipitation and daily mean temperature at the ERA5 grid point near Brown University in Providence, Rhode Island.

Bill Zhao, Weijia Wang, Chencheng Hou, and Guanxi Liu · DATA1030, Fall 2026

[Final presentation](report/Final_Presentation.pdf) · [Midterm report](report/Midterm_Report.pdf) · [Data dictionary](report/documentation/data_dictionary.md)

## Run

From the repository root:

```bash
conda env create -f environment.yml
conda activate weather1030
jupyter lab
```

Open a notebook from the table below. The historical inputs, predictions, and scores are included. The five-seed classifier notebook reproduces its summary and ROC figure from saved probabilities. Set `refit = True` there to train all eight models again.

| Analysis | Start here | Saved output |
| --- | --- | --- |
| Historical data and EDA | [Collection and plots](src/eda/report.py) | [Daily data](data/processed/BROWN-2006-2025.csv) · [EDA figures](figures/EDA/) |
| Choosing the lookback window | [Autoregression, 1–14 days](src/notebooks/shared/autoregression.ipynb) | [Validation scores](results/autoregression/) |
| Precipitation model selection | [Validation comparison](src/notebooks/shared/classifier_validation.ipynb) | [Validation figures](figures/validation/) |
| Ridge logistic regression | [Tuning, test results and SHAP](src/notebooks/classification/ridge.ipynb) | [Results](results/ridge/) · [Figures](figures/ridge/) |
| XGBoost classification | [XGBoost analysis](src/notebooks/classification/XGBoost_Classifier.ipynb) · [Bill’s classifier comparison](src/notebooks/classification/classifier.ipynb) | [Results](results/xgboost/) · [Figures](figures/xgboost/) |
| Eight classifiers and two baselines | [Five-seed test comparison](src/classifier_comparison/Five_Seed_Classifier_Table.ipynb) | [Scores and predictions](results/classifier_comparison/) · [ROC](figures/classifier_comparison/test_roc.png) |
| Temperature model comparison | [Regression notebook](src/notebooks/regression/updatemain.ipynb) · [Input experiments](report/documentation/regression_experiments.md) | [Validation results](results/regression_experiments/) |
| Polynomial Lasso | [Historical analysis](src/regression_experiments/poly_lasso/Poly_Lasso_Regression.ipynb) · [Forecast API experiment](src/regression_experiments/forecast_poly_lasso/Poly_Lasso_Forecast_API.ipynb) | [Historical results](results/poly_lasso/) · [Forecast results](results/forecast_poly_lasso/) |
| Support vector regression | [Presentation analysis](src/notebooks/regression/SVR_Regressor.ipynb) · [Guanxi Liu’s interpretability notebook](src/notebooks/regression/SVR_Interpretability.ipynb) | [Results](results/svr/) · [Figures](figures/svr/) |

To run Guanxi Liu’s SVR interpretability notebook, install LIME in the project environment with `python -m pip install lime` and open the notebook in Jupyter.

## Data and evaluation

The final models use 6,941 consecutive daily records from January 1, 2006 through January 1, 2025. A wet day has WMO weather code ≥ 51, including drizzle, rain and snow. Seven lag days leave 6,934 target dates. The first 5,547 form the development set. The last 1,387 form the test set, beginning March 17, 2021.

The reference split uses five expanding folds with 924 validation days each. The five-seed classification analysis also uses 365-day validation windows at seed-specific start dates. The individual Ridge presentation uses wind in degrees (133 inputs). The final all-model table uses sine and cosine for Ridge (140 inputs), a fixed probability cutoff of 0.50, and five test scores per model. Its ROC markers show test performance at cutoffs selected on validation. These two Ridge runs have separate result folders.

The midterm [feature-preparation notebook](src/Weather_Project.ipynb) uses the separate 2001–2025 archive and a 63-day history. To run that pipeline from the command line, install it with `python -m pip install -e src/environment --no-deps` and run `python -m weather_project --stage prepare`. The Forecast API experiments use their recorded forecast inputs. The data dictionary documents the historical collections and units.

## Environment and files

The classification results use Python 3.14.6, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, XGBoost 3.2.0 and SHAP 0.52.0. See the [pinned packages](src/environment/requirements.txt). The saved Polynomial Lasso fits used Python 3.12.2 and scikit-learn 1.6.1; their [run metadata](results/poly_lasso/run_metadata.json) records the original versions.

`data/` holds raw and processed inputs, `src/` the notebooks and Python code, `figures/` the plots, `results/` the predictions, metrics and fitted models, and `report/` the PDFs and documentation. Bill’s historical files are organized by purpose in these same directories. The [file history](report/documentation/file_history.csv) maps their original names to their current locations.

Run `python src/eda/report.py` to plot the included historical CSV. Add `--refresh` to download a fresh copy. Run `python -m unittest discover -s src/tests -v` for the feature-preparation checks.

Weather data from [Open-Meteo](https://open-meteo.com/) and Copernicus ERA5 are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code is available under the [MIT License](LICENSE).
