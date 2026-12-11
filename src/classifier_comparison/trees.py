"""Refit the team's five-seed random forest and early-stopped XGBoost pipelines."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 7, 19, 73, 101]


def load_data():
    """Build seven prior-day lags on the complete daily grid."""
    weather = pd.read_csv(ROOT / "data/processed/BROWN-2006-2025.csv", parse_dates=["date"]).set_index("date")
    assert weather.index.equals(pd.date_range("2006-01-01", "2025-01-01", name="date"))
    weather["weather_code"] = weather.weather_code.ge(51).astype(int)
    x = pd.DataFrame({f"{name}_lag{lag}": weather[name].shift(lag)
                      for name in weather for lag in range(1, 8)}).iloc[7:]
    assert x.shape == (6934, 133) and x.notna().all().all()
    return x, weather.weather_code.loc[x.index]


def grow_forest(x, y, depth, seed):
    return RandomForestClassifier(n_estimators=100, max_depth=depth, max_features="sqrt",
                                  n_jobs=1, random_state=seed).fit(x, y)


def booster_params(seed):
    return dict(learning_rate=.01, max_depth=4, tree_method="hist",
                eval_metric="logloss", random_state=seed, n_jobs=1)


def grow_xgboost(x, y, seed):
    """Select a tree count on the tail of training and refit on all training dates."""
    params = booster_params(seed)
    scout = XGBClassifier(**params, n_estimators=2000, early_stopping_rounds=20)
    scout.fit(x.iloc[:-365], y.iloc[:-365], eval_set=[(x.iloc[-365:], y.iloc[-365:])], verbose=False)
    trees = scout.best_iteration + 1
    return XGBClassifier(**params, n_estimators=trees).fit(x, y), trees


def forecast(seed, model, fold, truth, probability):
    return pd.DataFrame({"Seed": seed, "Model": model, "Fold": fold, "Date": truth.index,
                         "Observed": truth.to_numpy(), "Probability": probability.astype("float64")})


def run_seed(seed, features, target, folds):
    """Tune on chronological folds, then score a single refit on the held-out dates."""
    dev = features.loc[:"2021-03-16"]
    test = features.loc["2021-03-17":]
    assert (len(dev), len(test)) == (5547, 1387)
    schedule = folds.loc[folds.Run.eq(f"Seed {seed}")].sort_values("Fold")
    assert list(schedule.Fold) == list(range(1,6))
    records, all_probabilities = [], {}
    for row in schedule.to_dict("records"):
        fold = row["Fold"]
        x = dev.loc[row["Train start"]:row["Train end"]]
        v = dev.loc[row["Validation start"]:row["Validation end"]]
        assert len(x) == row["Train days"] and len(v) == 365 and x.index[-1] < v.index[0]
        y, truth = target.loc[x.index], target.loc[v.index]
        for depth in [4, 6, 10]:
            pred = grow_forest(x, y, depth, seed).predict_proba(v)[:,1]
            all_probabilities[fold, "Random Forest", depth] = forecast(seed, "Random Forest", fold, truth, pred)
            records.append([seed, fold, "Random Forest", depth, 100, log_loss(truth, pred)])
        booster, trees = grow_xgboost(x, y, seed)
        pred = booster.predict_proba(v)[:,1]
        all_probabilities[fold, "XGBoost", 4] = forecast(seed, "XGBoost", fold, truth, pred)
        records.append([seed, fold, "XGBoost", 4, trees, log_loss(truth, pred)])
        print(f"seed {seed}, fold {fold} finished", flush=True)
    grid = pd.DataFrame(records, columns=["Seed", "Fold", "Model", "Max depth", "Trees", "Log loss"])
    settings = grid.groupby(["Model", "Max depth"], as_index=False)["Log loss"].mean()
    best = settings.loc[settings.groupby("Model")["Log loss"].idxmin()]
    validation, final, picked = [], [], []
    for name, depth, score in best.itertuples(index=False, name=None):
        validation.extend(all_probabilities[k, name, depth] for k in range(1,6))
        if name == "XGBoost":
            # Bill refits with the rounded mean tree count from the five folds.
            trees = int(round(grid.loc[grid.Model.eq(name), "Trees"].mean()))
            model = XGBClassifier(**booster_params(seed), n_estimators=trees).fit(dev, target.loc[dev.index])
        else:
            trees = 100
            model = grow_forest(dev, target.loc[dev.index], depth, seed)
        final.append(forecast(seed, name, 0, target.loc[test.index], model.predict_proba(test)[:,1]))
        picked.append([seed, name, depth, trees, score])
    selected = pd.DataFrame(picked, columns=["Seed", "Model", "Max depth", "Refit trees", "Validation log loss"])
    return grid, selected, pd.concat(validation), pd.concat(final)


def main():
    x, y = load_data()
    folds = pd.read_csv(ROOT / "data/processed/classifier_folds.csv")
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(lambda seed: run_seed(seed, x, y, folds), SEEDS))
    (ROOT / "results/classifier_comparison").mkdir(parents=True, exist_ok=True)
    for tables, filename in zip(zip(*runs), ["grid", "settings", "validation", "test"]):
        df = pd.concat(tables, ignore_index=True)
        if filename in ("validation", "test"):
            assert df.groupby(["Seed","Model"]).size().eq(1825 if filename == "validation" else 1387).all()
            assert not df.duplicated(["Seed", "Model", "Date"]).any()
        df.to_csv(ROOT / "results/classifier_comparison" / f"trees_{filename}.csv", index=False)


if __name__ == "__main__":
    main()
