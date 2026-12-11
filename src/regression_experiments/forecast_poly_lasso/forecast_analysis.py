"""Forecast API-only exploratory polynomial Lasso regression."""
from pathlib import Path
import hashlib
import json
import platform
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLars, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[2]
DATA = PROJECT_ROOT / 'data/forecast_poly_lasso/forecast_daily.csv'
OUT = PROJECT_ROOT / 'results/forecast_poly_lasso'
FIG = PROJECT_ROOT / 'figures/forecast_poly_lasso'
ALPHAS = np.logspace(0, -3, 10)
ALPHA = .1


def fetch_data():
    import requests
    from datetime import datetime, timezone
    fields = ['weather_code','temperature_2m_mean','temperature_2m_max','temperature_2m_min',
        'cloud_cover_mean','relative_humidity_2m_mean','surface_pressure_mean','pressure_msl_mean',
        'precipitation_sum','rain_sum','snowfall_sum','precipitation_hours','wind_speed_10m_max',
        'wind_gusts_10m_max','wind_direction_10m_dominant','shortwave_radiation_sum',
        'et0_fao_evapotranspiration','sunshine_duration','daylight_duration']
    params = dict(latitude=41.82682,longitude=-71.40293,daily=','.join(fields),
        past_days=92,forecast_days=0,timezone='America/New_York',temperature_unit='celsius',
        wind_speed_unit='kmh',precipitation_unit='mm')
    response=requests.get('https://api.open-meteo.com/v1/forecast',params=params,timeout=60)
    response.raise_for_status()
    data=response.json()
    frame=pd.DataFrame(data['daily']).rename(columns={'time':'date'})
    assert set(frame)==set(['date']+fields)
    assert not frame.isna().any().any(), 'Missing fields: stop and inspect; no silent imputation.'
    from zoneinfo import ZoneInfo
    assert pd.to_datetime(frame.date).max().date()<datetime.now(ZoneInfo('America/New_York')).date()
    DATA.parent.mkdir(parents=True, exist_ok=True)
    (DATA.parent/'response.json').write_text(response.text)
    frame.to_csv(DATA,index=False)
    request=dict(endpoint='https://api.open-meteo.com/v1/forecast',parameters=params,
        requested_at_UTC=datetime.now(timezone.utc).isoformat(),url=response.url,
        response_sha256=hashlib.sha256(response.content).hexdigest(),
        units=data['daily_units'],grid={k:data[k] for k in ['latitude','longitude','elevation','timezone']})
    (DATA.parent/'request.json').write_text(json.dumps(request,indent=2))
    print('Saved Forecast API snapshot:',len(frame),'days',frame.date.min(),frame.date.max(),flush=True)


def load_data():
    raw=pd.read_csv(DATA,parse_dates=['date'])
    assert raw.date.is_unique and raw.date.is_monotonic_increasing
    assert raw.date.equals(pd.Series(pd.date_range(raw.date.min(),raw.date.max())))
    assert not raw.isna().any().any()
    raw['weather_code']=raw.weather_code.ge(51).astype(int)
    fields=['temperature_2m_mean','temperature_2m_max','temperature_2m_min','weather_code'] + [
        c for c in raw if c not in ['date','temperature_2m_mean','temperature_2m_max','temperature_2m_min','weather_code']]
    X=pd.DataFrame({f'{c}_lag{k}':raw[c].shift(k) for c in fields for k in range(1,8)}).iloc[7:].reset_index(drop=True)
    y=raw.temperature_2m_mean.iloc[7:].reset_index(drop=True)
    dates=raw.date.iloc[7:].reset_index(drop=True)
    boundary=int(len(X)*.8)
    assert X.shape[1]==133 and len(X)>=60
    return raw,X,y,dates,boundary


class PolynomialLasso:
    """Fit the explicit standardized quadratic basis, predict retained terms only."""
    def fit(self, X, y, alpha=ALPHA):
        self.features = list(X.columns)
        numeric = [c for c in X if not c.startswith('weather_code')]
        binary = [c for c in X if c.startswith('weather_code')]
        self.prep = ColumnTransformer([('con', StandardScaler(), numeric),
                                       ('bin', 'passthrough', binary)])
        A = self.prep.fit_transform(X)
        self.names = numeric + binary
        self.poly = PolynomialFeatures(degree=2, include_bias=False)
        Z = self.poly.fit_transform(A)
        self.scale = StandardScaler()
        Z = np.asfortranarray(self.scale.fit_transform(Z))
        # Warm-start coordinate descent from a LARS candidate; explicitly
        # verify both active and inactive optimality conditions afterward.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            initial = LassoLars(alpha=alpha, max_iter=10000, eps=1e-6).fit(Z,y)
        model = Lasso(alpha=alpha,tol=1e-6,max_iter=1000000,
                      selection='random',random_state=0,warm_start=True)
        model.coef_=initial.coef_.copy()
        model.intercept_=initial.intercept_
        model.fit(Z,y)
        self.coef = model.coef_.copy()
        self.intercept = float(model.intercept_)
        residual=np.asarray(y)-model.predict(Z)
        gradient=Z.T @ residual/len(y)
        active=np.flatnonzero(self.coef)
        corr=np.abs(gradient);corr[active]=0
        active_error=np.max(np.abs(gradient[active]-alpha*np.sign(self.coef[active]))) if len(active) else 0.
        if corr.max()>alpha+1e-4 or active_error>1e-4 or model.n_iter_>=1000000:
            raise RuntimeError(f'Lasso optimality check failed: active={active_error}, excluded={corr.max()}, alpha={alpha}')
        self.active = np.flatnonzero(self.coef)
        self.term_names = self.poly.get_feature_names_out(self.names)
        self.powers = self.poly.powers_[self.active]
        self.alpha = alpha
        self.excluded_kkt = float(corr.max())
        self.background = A.mean(axis=0)
        self.background_products = self._products(A).mean(axis=0)
        return self

    def _products(self, A):
        Z = np.ones((len(A), len(self.active)))
        for term, powers in enumerate(self.powers):
            ids = np.flatnonzero(powers)
            for column in ids:
                Z[:, term] *= A[:, column] ** powers[column]
        return Z

    def contributions(self, X):
        A = self.prep.transform(X)
        terms = self._products(A)
        beta = self.coef[self.active]/self.scale.scale_[self.active]
        # Exact interventional SHAP for a degree-two polynomial using the
        # empirical training distribution as the background.
        contributions = np.zeros_like(A)
        base = self.intercept + np.sum(
            (self.background_products-self.scale.mean_[self.active])*beta)
        for j, powers in enumerate(self.powers):
            ids = np.flatnonzero(powers)
            if len(ids)==1:
                contributions[:, ids[0]] += beta[j]*(terms[:,j]-self.background_products[j])
            else:
                a,b = ids
                ma,mb = self.background[a],self.background[b]
                mab = self.background_products[j]
                contributions[:,a] += .5*beta[j]*(A[:,a]*mb-mab+A[:,a]*A[:,b]-ma*A[:,b])
                contributions[:,b] += .5*beta[j]*(ma*A[:,b]-mab+A[:,a]*A[:,b]-A[:,a]*mb)
        prediction = self.predict(X)
        np.testing.assert_allclose(base+contributions.sum(axis=1),prediction,atol=1e-8)
        return float(base), contributions

    def predict(self, X):
        terms = self._products(self.prep.transform(X))
        return self.intercept + ((terms-self.scale.mean_[self.active])
                /self.scale.scale_[self.active]) @ self.coef[self.active]


def metrics(y, prediction):
    return dict(RMSE=mean_squared_error(y,prediction)**.5,
                MAE=mean_absolute_error(y,prediction),R2=r2_score(y,prediction),
                bias=float(np.mean(prediction-y)))


def run(tune=False):
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    raw,X,y,dates,boundary = load_data()
    Xdev,ydev = X.iloc[:boundary],y.iloc[:boundary]
    rows=[]
    for fold,(train,valid) in enumerate(TimeSeriesSplit(n_splits=5).split(Xdev),1):
        for alpha in (ALPHAS if tune else [ALPHA]):
            model = PolynomialLasso().fit(Xdev.iloc[train],ydev.iloc[train],alpha)
            row=dict(fold=fold,alpha=alpha,train_first=str(dates.iloc[train[0]].date()),
                     train_last=str(dates.iloc[train[-1]].date()),n_train=len(train),
                     validation_first=str(dates.iloc[valid[0]].date()),
                     validation_last=str(dates.iloc[valid[-1]].date()),n_validation=len(valid),
                     train_RMSE=metrics(ydev.iloc[train],model.predict(Xdev.iloc[train]))['RMSE'],
                     **metrics(ydev.iloc[valid],model.predict(Xdev.iloc[valid])),
                     retained_terms=len(model.active),excluded_kkt=model.excluded_kkt)
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
            print('validation',fold,alpha,round(row['RMSE'],4),flush=True)
    validation=pd.DataFrame(rows)
    alpha=float(validation.groupby('alpha').RMSE.mean().idxmin()) if tune else ALPHA
    model=PolynomialLasso().fit(Xdev,ydev,alpha)
    # Compare compact inference with the complete explicit design.
    probe=X.iloc[boundary:boundary+20]
    full=model.scale.transform(model.poly.transform(model.prep.transform(probe))) @ model.coef+model.intercept
    np.testing.assert_allclose(model.predict(probe),full,atol=1e-8)
    joblib.dump(model.__dict__,OUT/'model.joblib')
    evaluation=[]
    preds=[]
    temp=[f'temperature_2m_mean_lag{k}' for k in range(1,8)]
    baseline=LinearRegression().fit(Xdev[temp],ydev)
    for label,idx in [('train',np.arange(boundary)),('test',np.arange(boundary,len(X)))]:
        yp=model.predict(X.iloc[idx])
        for name,p in [('Poly Lasso',yp),('Temperature-only linear',baseline.predict(X.iloc[idx][temp])),
                       ('Yesterday temperature',X.iloc[idx].temperature_2m_mean_lag1.to_numpy())]:
            evaluation.append(dict(split=label,model=name,**metrics(y.iloc[idx],p)))
        preds.append(pd.DataFrame(dict(date=dates.iloc[idx].values,split=label,
                      actual=y.iloc[idx].values,predicted=yp,residual=y.iloc[idx].values-yp)))
    pd.DataFrame(evaluation).to_csv(OUT/'metrics.csv',index=False)
    predictions=pd.concat(preds,ignore_index=True)
    predictions.to_csv(OUT/'predictions.csv',index=False)
    terms=pd.DataFrame(dict(term=model.term_names,coefficient=model.coef))
    terms['degree']=model.poly.powers_.sum(axis=1)
    terms['absolute_coefficient']=terms.coefficient.abs()
    terms.sort_values('absolute_coefficient',ascending=False).to_csv(OUT/'coefficients.csv',index=False)
    test=X.iloc[boundary:].copy()
    base,shap=model.contributions(test)
    pd.DataFrame(shap,columns=model.names).assign(date=dates.iloc[boundary:].values).to_csv(OUT/'shap_values.csv',index=False)
    pd.DataFrame(dict(feature=model.names,mean_absolute_SHAP=np.abs(shap).mean(axis=0))).sort_values('mean_absolute_SHAP',ascending=False).to_csv(OUT/'shap_importance.csv',index=False)
    seasons=predictions.loc[predictions.split.eq('test')].copy()
    month=pd.to_datetime(seasons.date).dt.month
    seasons['season']=month.map({12:'Winter',1:'Winter',2:'Winter',3:'Spring',4:'Spring',5:'Spring',6:'Summer',7:'Summer',8:'Summer',9:'Autumn',10:'Autumn',11:'Autumn'})
    for key,values in [('season',seasons.season),
                       ('temperature',pd.cut(seasons.actual,[-np.inf,0,10,20,np.inf],labels=['Below 0','0 to 10','10 to 20','Above 20']))]:
        data=[]
        for group,block in seasons.groupby(values,observed=True):
            data.append(dict(group=str(group),n=len(block),**metrics(block.actual,block.predicted)))
        pd.DataFrame(data).to_csv(OUT/f'errors_by_{key}.csv',index=False)
    corr=Xdev.corr().abs()
    # Connected components of training-only abs(correlation) >= .9.
    remaining=set(X.columns);groups=[]
    for column in X:
        if column not in remaining:continue
        group={column};pending=[column];remaining.remove(column)
        while pending:
            current=pending.pop()
            neighbors=set(corr.index[corr[current].ge(.9)]) & remaining
            remaining-=neighbors;group|=neighbors;pending.extend(sorted(neighbors))
        groups.append(sorted(group))
    for c in raw.columns:
        if c!='date':
            groups.append([k for k in X if k.rsplit('_lag',1)[0]==c])
    groups += [[k for k in X if k.endswith(f'_lag{lag}')] for lag in range(1,8)]
    rows=[];origin=metrics(y.iloc[boundary:],model.predict(test))['RMSE']
    for i,group in enumerate(groups):
        category='Correlation group' if i<len(groups)-26 else ('Weather field' if i<len(groups)-7 else 'Lag day')
        if category=='Weather field':name=group[0].rsplit('_lag',1)[0]
        elif category=='Lag day':name='lag'+group[0].rsplit('_lag',1)[1]
        else:name=group[0] if len(group)==1 else f'Correlated group {i+1}'
        vals=[]
        for seed in range(5):
            order=np.random.default_rng(seed).permutation(len(test))
            shuffled=test.copy()
            shuffled[group]=test.iloc[order][group].to_numpy()
            vals.append(metrics(y.iloc[boundary:],model.predict(shuffled))['RMSE']-origin)
        rows.append(dict(group=name,category=category,n_features=len(group),members=';'.join(group),
                         mean_RMSE_increase=np.mean(vals),permutation_SD=np.std(vals),**{f'repeat_{k}':v for k,v in enumerate(vals)}))
    pd.DataFrame(rows).to_csv(OUT/'permutation_importance.csv',index=False)
    metadata=dict(data_source='Forecast API model output; not observations or ERA5', endpoint='https://api.open-meteo.com/v1/forecast', target='Next-day API-modeled mean temperature', raw_days=len(raw), training_first=str(dates.iloc[0].date()), training_last=str(dates.iloc[boundary-1].date()), source_commit='a924195733ffa5c590f956755914da65b733a57d',source_csv=str(DATA.relative_to(PROJECT_ROOT)),
                  source_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),alpha=alpha,
                  tuning=tune,training_rows=boundary,test_rows=len(X)-boundary,
                  test_start=str(dates.iloc[boundary].date()),test_end=str(dates.iloc[-1].date()),
                  raw_predictors=X.shape[1],polynomial_terms=len(model.coef),retained_terms=len(model.active),
                  shap_baseline=base,solver='LARS warm start plus random coordinate descent, tol=1e-6 max_iter=1000000; active and excluded KKT tolerance=1e-4',
                  versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                                scipy=scipy.__version__,sklearn=sklearn.__version__))
    (OUT/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
    print('Completed',metadata,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--tune',action='store_true')
    parser.add_argument('--refresh',action='store_true')
    args=parser.parse_args()
    if args.refresh or not DATA.exists(): fetch_data()
    with threadpool_limits(limits=2):
        run(tune=args.tune)
