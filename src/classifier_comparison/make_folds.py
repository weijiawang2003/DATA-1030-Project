"""Recreate the team's chronological validation dates from its five random seeds."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 7, 19, 73, 101]


def main():
    dates = pd.read_csv(ROOT / "data/processed/BROWN-2006-2025.csv", parse_dates=["date"]).date.iloc[7:].reset_index(drop=True)
    dates = dates.iloc[:5547]
    blocks = np.array_split(np.arange(len(dates)), 6)
    runs = {"Reference": list(TimeSeriesSplit(n_splits=5).split(dates))}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        windows = []
        for block in blocks[1:]:
            start = int(rng.integers(block[0], block[-1] - 365 + 2))
            windows.append((np.arange(start), np.arange(start, start+365)))
        runs[f"Seed {seed}"] = windows
    rows = []
    for run, windows in runs.items():
        for i, (train, val) in enumerate(windows, 1):
            rows.append([run,i,dates.iloc[train[0]].date(),dates.iloc[train[-1]].date(),
                         dates.iloc[val[0]].date(),dates.iloc[val[-1]].date(),len(train),len(val)])
    pd.DataFrame(rows, columns=["Run","Fold","Train start","Train end","Validation start",
                                "Validation end","Train days","Validation days"]).to_csv(ROOT/"data/processed/classifier_folds.csv",index=False)


if __name__ == "__main__":
    main()
