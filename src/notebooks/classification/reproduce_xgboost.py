"""Reproduce the XGBoost model used for the presentation examples."""

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]


def lagged_inputs(weather):
    return pd.DataFrame({
        f"{name}_lag{lag}": weather[name].shift(lag)
        for name in weather for lag in range(1, 8)
    })


def run():
    historical = pd.read_csv(ROOT / "data/processed/BROWN-2006-2025.csv", index_col="date")
    historical["weather_code"] = (historical["weather_code"] >= 51).astype(int)
    features = lagged_inputs(historical).iloc[7:]
    target = historical.loc[features.index, "weather_code"]
    train, test, y_train, y_test = train_test_split(features, target, test_size=0.2, shuffle=False)

    flags = [name for name in train if name.startswith("weather_code")]
    numeric = [name for name in train if name not in flags]
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), numeric), ("wet", "passthrough", flags),
    ])
    model = make_pipeline(preprocessing, xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.01, max_depth=4, random_state=42, n_jobs=-1,
    ))
    model.fit(train, y_train)
    output = ROOT / "results/xgboost"
    output.mkdir(parents=True, exist_ok=True)
    probabilities = model.predict_proba(test)[:, 1]
    pd.DataFrame({"wet": y_test, "probability_wet": probabilities}).to_csv(output / "test_predictions.csv")

    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    best = thresholds[np.argmin(np.hypot(fpr, 1 - tpr))]
    rows = []
    for cutoff, threshold in [("default", 0.5), ("test_roc_exact", best), ("test_roc_grid", 0.46)]:
        predicted = probabilities >= threshold
        rows.append([cutoff, threshold, log_loss(y_test, probabilities), roc_auc_score(y_test, probabilities),
                     accuracy_score(y_test, predicted), precision_score(y_test, predicted),
                     recall_score(y_test, predicted), f1_score(y_test, predicted),
                     *confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()])
    columns = "cutoff threshold log_loss roc_auc accuracy precision recall f1 tn fp fn tp".split()
    pd.DataFrame(rows, columns=columns).to_csv(output / "test_metrics.csv", index=False)

    recent = pd.read_csv(ROOT / "data/forecast_xgboost/presentation_daily.csv", index_col="date")
    recent["weather_code"] = (recent["weather_code"] >= 51).astype(int)
    recent.loc["2026-12-07"] = np.nan
    cases = pd.concat([test.loc[["2024-07-23"]], lagged_inputs(recent).iloc[[-1]][train.columns]])
    inputs = xgb.DMatrix(preprocessing.transform(cases))
    contributions = model[-1].get_booster().predict(inputs, pred_contribs=True)
    wet_probability = model.predict_proba(cases)[:, 1]
    pd.DataFrame({"target_date": cases.index, "base_log_odds": contributions[:, -1],
                  "probability_wet": wet_probability}).to_csv(output / "explained_predictions.csv", index=False)
    names = numeric + flags
    explanations = [
        pd.DataFrame({"date": day, "feature": names, "value": cases.loc[day, names].values,
                      "shap_log_odds": row[:-1]})
        for day, row in zip(cases.index, contributions)
    ]
    pd.concat(explanations).to_csv(output / "local_shap.csv", index=False)


if __name__ == "__main__":
    run()
