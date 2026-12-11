"""Repeat the logistic, SVC and KNN pipelines on five chronological schedules."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (42, 7, 19, 73, 101)
GRIDS = {
    "Ridge": [{"alpha": a} for a in np.logspace(0, 3, 31)],
    "Lasso": [{"alpha": a} for a in 10.0 ** np.array([0, .5, .8, 1, 1.1, 1.3, 1.5, 2, 3])],
    "Logistic Regression": [{}],
    "KNN (uniform)": [{"k": k} for k in (25, 55, 95)],
    "KNN (distance)": [{"k": k} for k in (25, 55, 95)],
    "SVC": [{"C": c, "gamma": g} for c in (100, 1000) for g in (.0001, 10 ** -3.5)]
}


def inputs():
    """Construct strictly lagged features from the daily source."""
    d = pd.read_csv(ROOT / "data/processed/BROWN-2006-2025.csv", parse_dates=["date"]).set_index("date")
    assert d.index.equals(pd.date_range("2006-01-01", "2025-01-01")) and d.notna().all().all()
    wet = d.weather_code.ge(51).astype(int)
    raw = d.assign(weather_code=wet)
    circular = raw.copy()
    angle = np.deg2rad(circular.pop("wind_direction_10m_dominant"))
    circular["wind_direction_sin"] = np.sin(angle)
    circular["wind_direction_cos"] = np.cos(angle)

    def lag(table):
        return pd.DataFrame({f"{name}_lag{k}": table[name].shift(k)
                             for name in table for k in range(1, 8)}).iloc[7:]

    x, xc = lag(raw), lag(circular)
    assert x.shape == (6934, 133) and xc.shape == (6934, 140)
    return x, xc, wet.loc[x.index]


def scaler(x):
    flags = [c for c in x if c.startswith("weather_code_")]
    nums = [c for c in x if c not in flags]
    return ColumnTransformer([("con", StandardScaler(), nums), ("bin", "passthrough", flags)])


def transform_fold(x, xc, y, train, valid):
    """Fit preprocessing only on dates used to fit each estimator."""
    out = {}
    for rep, data in [("raw", x), ("circular", xc)]:
        a, b = data.loc[train], data.loc[valid]
        tr = scaler(a).fit(a)
        out[rep] = (tr.transform(a), y.loc[train], tr.transform(b))
    a, b = x.loc[train], x.loc[valid]
    n = int(.8 * len(a))
    tr = scaler(a).fit(a.iloc[:n])
    out["svc"] = (tr.transform(a.iloc[:n]), y.loc[train].iloc[:n],
                  tr.transform(a.iloc[n:]), y.loc[train].iloc[n:], tr.transform(b))
    return out


def predict(model, params, blocks, seed):
    """Fit a candidate and return wet-day probabilities."""
    if model == "SVC":
        a, ya, cal, yc, b = blocks["svc"]
        est = SVC(**params, cache_size=320, random_state=seed).fit(a, ya)
        calibrator = LogisticRegression(C=np.inf, max_iter=1000)
        calibrator.fit(est.decision_function(cal).reshape(-1, 1), yc)
        return calibrator.predict_proba(est.decision_function(b).reshape(-1, 1))[:, 1]
    a, ya, b = blocks["circular" if model == "Ridge" else "raw"]
    if model == "Ridge":
        est = LogisticRegression(C=1/params["alpha"], l1_ratio=0, solver="lbfgs", max_iter=10000)
    elif model == "Lasso":
        est = LogisticRegression(C=1/params["alpha"], l1_ratio=1, solver="liblinear",
                                 random_state=seed, max_iter=10000)
    elif model == "Logistic Regression":
        est = LogisticRegression(C=np.inf, max_iter=10000)
    else:
        est = KNeighborsClassifier(n_neighbors=params["k"], algorithm="brute", n_jobs=1,
                                   weights="distance" if model == "KNN (distance)" else "uniform")
    return est.fit(a, ya).predict_proba(b)[:, 1]


def output_rows(seed, model, fold, y, p):
    return pd.DataFrame({"Seed": seed, "Model": model, "Fold": fold, "Date": y.index,
                         "Observed": y.to_numpy(), "Probability": p})


def run(seed):
    """Select parameters using mean fold log loss, then fit and score the holdout."""
    x, xc, y = inputs()
    dev = x.index[:5547]
    test = x.index[5547:]
    assert dev[-1] < test[0] == pd.Timestamp("2021-03-17")
    schedule = pd.read_csv(ROOT / "data/processed/classifier_folds.csv")
    folds = schedule[schedule.Run.eq(f"Seed {seed}")].sort_values("Fold")
    assert list(folds.Fold) == [1, 2, 3, 4, 5]
    grid_rows, selections, val_rows, test_rows, probabilities = [], [], [], [], {}
    with threadpool_limits(limits=1):
        for row in folds.to_dict("records"):
            k = row["Fold"]
            train = x.loc[row["Train start"]:row["Train end"]].index
            valid = x.loc[row["Validation start"]:row["Validation end"]].index
            assert len(train) == row["Train days"] and len(valid) == row["Validation days"] == 365
            assert train[-1] < valid[0] < valid[-1] <= dev[-1]
            blocks = transform_fold(x, xc, y, train, valid)
            for model, grid in GRIDS.items():
                for i, params in enumerate(grid):
                    p = predict(model, params, blocks, seed)
                    loss = log_loss(y.loc[valid], p)
                    grid_rows.append((seed, model, k, i, json.dumps(params), loss))
                    probabilities[model, k, i] = (y.loc[valid], p)

        grid_scores = pd.DataFrame(grid_rows, columns=["Seed","Model","Fold","Candidate","Setting","Log loss"])
        final_blocks = transform_fold(x, xc, y, dev, test)
        for model, grid in GRIDS.items():
            means = grid_scores[grid_scores.Model.eq(model)].groupby("Candidate")["Log loss"].mean()
            winner = int(means.idxmin())
            params = grid[winner]
            selections.append((seed, model, json.dumps(params), means.at[winner]))
            for fold in range(1, 6):
                truth, p = probabilities[model, fold, winner]
                val_rows.append(output_rows(seed, model, fold, truth, p))
            p = predict(model, params, final_blocks, seed)
            test_rows.append(output_rows(seed, model, 0, y.loc[test], p))
    print(f"Finished seed {seed}", flush=True)
    settings = pd.DataFrame(selections, columns=["Seed","Model","Setting","Validation log loss"])
    return pd.concat(val_rows), pd.concat(test_rows), grid_scores, settings


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(run, SEEDS))
    out = ROOT / "results/classifier_comparison"
    out.mkdir(parents=True, exist_ok=True)
    for position, name in enumerate(["validation", "test", "grid", "settings"]):
        pd.concat(batch[position] for batch in batches).to_csv(out / f"linear_{name}.csv", index=False)
