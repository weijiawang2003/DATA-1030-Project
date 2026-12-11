"""Calculate wet-class metrics separately for each chronological run."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/classifier_comparison'
SEEDS = [42, 7, 19, 73, 101]
MODELS = ['XGBoost', 'Random Forest', 'Ridge', 'SVC', 'Lasso', 'Logistic Regression',
          'KNN (uniform)', 'KNN (distance)', 'Yesterday baseline', 'Always-wet baseline']
METRICS = ['Accuracy', 'Precision', 'Recall', 'F1']


def inputs():
    raw = pd.read_csv(ROOT / 'data/processed/BROWN-2006-2025.csv', parse_dates=['date']).set_index('date')
    wet = raw.weather_code.ge(51).astype(int)
    folds = pd.read_csv(ROOT / 'data/processed/classifier_folds.csv')
    return wet, folds


def period_predictions(part, wet, folds):
    df = pd.concat([pd.read_csv(RESULTS / f'{group}_{part}.csv', parse_dates=['Date'])
                    for group in ['linear', 'trees']], ignore_index=True)
    assert set(df.Model) == set(MODELS[:-2]) and set(df.Seed) == set(SEEDS)
    assert df.Probability.between(0, 1).all() and not df.duplicated(['Model', 'Seed', 'Date']).any()
    assert np.array_equal(wet.loc[df.Date], df.Observed)
    schedule = df.loc[df.Model.eq('Ridge'), ['Seed','Fold','Date','Observed']].copy()
    for seed in SEEDS:
        d = schedule.loc[schedule.Seed.eq(seed)]
        if part == 'test':
            assert set(d.Fold) == {0} and d.Date.tolist() == list(wet.loc['2021-03-17':'2025-01-01'].index)
        else:
            windows = folds.loc[folds.Run.eq(f'Seed {seed}')]
            for row in windows.to_dict('records'):
                expected = wet.loc[row['Validation start']:row['Validation end']].index
                assert list(expected) == d.loc[d.Fold.eq(row['Fold'])].Date.tolist()
    counts = df.groupby(['Seed', 'Fold', 'Date', 'Observed']).size()
    assert len(counts) == len(schedule) and counts.eq(len(MODELS)-2).all()
    yesterday = wet.shift(1).loc[schedule.Date].to_numpy()
    return pd.concat([df, schedule.assign(Model=MODELS[-2],Probability=yesterday),
                      schedule.assign(Model=MODELS[-1],Probability=1.)],ignore_index=True)


def scores(d, cutoff):
    y = d.Observed.to_numpy()
    label = d.Probability.to_numpy() >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, label, labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,label), Precision=precision_score(y,label,zero_division=0),
                Recall=recall_score(y,label), F1=f1_score(y,label), TN=tn, FP=fp, FN=fn, TP=tp)


def validation_cutoffs(validation):
    """Match Bill's ROC-distance rule using only the validation predictions."""
    choices = {}
    for (seed,name),d in validation.groupby(['Seed','Model']):
        if name in MODELS[-2:]:
            choices[seed,name]=.5
            continue
        thresholds=np.arange(101)/100
        y=d.Observed.to_numpy().astype(bool)
        pos=d.Probability.to_numpy()[:,None] >= thresholds
        dist=pos[~y].mean(axis=0)**2 + (1-pos[y].mean(axis=0))**2
        tied=np.flatnonzero(np.isclose(dist,dist.min(),rtol=0,atol=1e-14))
        i=tied[np.argmin(np.abs(thresholds[tied]-.50))]
        choices[seed,name]=thresholds[i]
    return choices


def summary(rows):
    g=rows.groupby('Model')[METRICS].agg(['mean','std']).reindex(MODELS)
    g.columns=[f"{metric} {'SD' if stat=='std' else 'mean'}" for metric,stat in g]
    return g


def main():
    wet, folds=inputs()
    validation=period_predictions('validation',wet,folds)
    test=period_predictions('test',wet,folds)
    choices=validation_cutoffs(validation)
    test_rows, alt_rows, fold_rows=[],[],[]
    for (seed,name),d in test.groupby(['Seed','Model']):
        common={'Seed':seed,'Model':name}
        test_rows.append({**common,'Cutoff':.50,**scores(d,.50)})
        t=choices[seed,name]
        alt_rows.append({**common,'Cutoff':t,**scores(d,t)})
    for (seed,name,fold),d in validation.groupby(['Seed','Model','Fold']):
        fold_rows.append(dict(Seed=seed,Model=name,Fold=fold,**scores(d,.5)))
    by_fold=pd.DataFrame(fold_rows)
    by_fold.to_csv(RESULTS/'validation_fold_metrics.csv',index=False)
    val=by_fold.groupby(['Seed','Model'])[METRICS].mean().reset_index()
    val.to_csv(RESULTS/'validation_by_seed.csv',index=False)
    summary(val).to_csv(RESULTS/'validation_summary.csv')
    for rows,tag in [(test_rows,'test'),(alt_rows,'validation_cutoff_test')]:
        by_seed=pd.DataFrame(rows)
        assert len(by_seed)==50 and by_seed[['TN','FP','FN','TP']].sum(axis=1).eq(1387).all()
        by_seed.to_csv(RESULTS/f'{tag}_by_seed.csv',index=False)
        summary(by_seed).to_csv(RESULTS/f'{tag}_summary.csv')
    table=pd.read_csv(RESULTS/'test_summary.csv').set_index('Model')
    means = table[[f"{metric} mean" for metric in METRICS]].copy()
    means.columns = METRICS
    means.to_csv(RESULTS / "test_means.csv", float_format="%.3f")
    pretty=pd.DataFrame({m:[f'{v:.4f} ± {s:.4f}' for v,s in zip(table[f'{m} mean'],table[f'{m} SD'])]
                          for m in METRICS},index=table.index)
    pretty.to_csv(RESULTS/'test_table.csv')
    print(pretty.to_string())


if __name__=='__main__':
    main()
