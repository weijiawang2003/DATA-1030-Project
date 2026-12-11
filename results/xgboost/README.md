# XGBoost presentation results

Run `python src/notebooks/classification/reproduce_xgboost.py` from the project root to regenerate the prediction, metric and SHAP tables. The December 6 presentation run used seed 42, depth 4, learning rate 0.01 and 300 trees. It used 5,547 development days and 1,387 test days. [Original notebook](https://github.com/weijiawang2003/DATA-1030-Project/blob/98b9ebe8806734aad2be4e3b490a49053d227c3e/team_project_bill/XGBoost_Classifier.ipynb)

The local explanation uses July 23, 2024, as labeled inside the slide's SHAP plot. The predicted wet-day probability was 73.7%. The December 7, 2026 forecast was 63.7%. SHAP values use log odds. The model's reference log odds were −0.1181.

The tuning and interpretation plots in `figures/xgboost/` are original notebook outputs. The test ROC and confusion matrix are the two images embedded on slide 13. The Providence wind map comes from slide 15. That slide combines a rounded ROC-grid cutoff with accuracy from the exact ROC cutoff. `test_metrics.csv` identifies each cutoff explicitly for the 300-tree model. Test-derived cutoffs are retrospective. The main five-seed comparison has separate results in `results/classifier_comparison/`.

The [updated notebook](../../src/notebooks/classification/XGBoost_Classifier.ipynb) selected 343 trees, scaled cloud cover and humidity separately, and used an updated December 6 weather snapshot. Its December 7 forecast is 63.9%. Both seven-day Open-Meteo snapshots from the notebook outputs are in `data/forecast_xgboost/`.
