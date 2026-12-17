"""TransferIQ V2H: bounded hyperparameter search on fixed V2C features.
Run: python src/market_value_v2h.py
Requires V2C's recent_form_features.csv. Development only, no model saved.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='2'
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from market_value_model import ROOT, TARGET, CAT, BASIC, ADV, GK, load_data, preprocess
from market_value_v2 import FOLDS, HISTORY, add_history, metrics, summarize, estimator
from market_value_v2c import FORM
from market_value_v2f import load_recent
from market_value_v2g import check_development

OUT=ROOT/'results'/'market_value_v2'/'hyperparameter_search'
RECENT=[c for c in FORM if c.endswith('_90d')]
BASE='V2C_90d'
# Fixed before observing any results from this search. No random internal validation.
SPECS={
    BASE: ('hgb',{}),
    'HGB_small_tree': ('hgb',{'max_leaf_nodes':10,'min_samples_leaf':25}),
    'HGB_large_tree': ('hgb',{'max_leaf_nodes':31,'min_samples_leaf':15}),
    'HGB_regularized': ('hgb',{'l2_regularization':25,'min_samples_leaf':25}),
    'HGB_slow': ('hgb',{'learning_rate':.025,'max_iter':360}),
    'HGB_short': ('hgb',{'max_iter':100}),
    'HGB_absolute_loss': ('hgb',{'loss':'absolute_error'}),
    'XGB_reference': ('xgb',{}),
    'XGB_shallow': ('xgb',{'max_depth':2,'n_estimators':250,'reg_lambda':15}),
}

def make_regressor(name):
    kind,params=SPECS[name]
    return estimator(kind).set_params(**params)


def make_preprocessor(advanced):
    def numeric():
        return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())])
    return ColumnTransformer(list(preprocess(advanced).transformers)+[
        ('history',numeric(),HISTORY),('recent_form',numeric(),RECENT)],remainder='drop')


def predictions(train,val,advanced):
    """Fit preprocessing once per fold/cohort, exactly as V2C. Fit regressors only on training."""
    features=CAT+BASIC+(ADV+GK if advanced else [])+HISTORY+RECENT
    prep=make_preprocessor(advanced)
    Xtr=prep.fit_transform(train[features]); Xva=prep.transform(val[features])
    y=train[TARGET].to_numpy(dtype=float)/1e6-train.prior_value_m.to_numpy(dtype=float)
    prior=val.prior_value_m.to_numpy(dtype=float)
    yield 'PriorValue',prior.copy()
    for name in SPECS:
        model=make_regressor(name)
        model.fit(Xtr,y)
        p=model.predict(Xva)+prior
        if not np.isfinite(p).all(): raise ValueError(f'Nonfinite predictions: {name}')
        yield name,np.maximum(p,0)


def run(df,out=OUT):
    check_development(df)
    if df.prior_value_m.dropna().le(0).any(): raise ValueError('Invalid prior values')
    records=[]; coverage=[]; sequential=[]
    for season in FOLDS:
        tr0=df.loc[df.season_start.lt(season)&df.prior_value_m.notna()]
        va0=df.loc[df.season_start.eq(season)&df.prior_value_m.notna()]
        for cohort,advanced in [('all_with_history',False),('common_with_history',True)]:
            tr=tr0[tr0.advanced_available] if advanced else tr0
            va=va0[va0.advanced_available] if advanced else va0
            if min(len(tr),len(va))<2 or tr.valuation_date.max()>=va.valuation_date.min(): raise ValueError('Invalid fold')
            coverage.append(dict(season_start=season,cohort=cohort,train_rows=len(tr),validation_rows=len(va)))
            print(f'\n=== {season}/{str(season+1)[-2:]} {cohort}: {len(tr)} train, {len(va)} validation ===',flush=True)
            # Optional rolling selection: select using earlier development folds only.
            earlier=[r for r in records if r.cohort.iloc[0]==cohort and r.season_start.iloc[0]<season]
            if earlier:
                old=summarize(pd.concat(earlier,ignore_index=True),['model'])
                selected=old.sort_values(['mae_eur_m','model']).model.iloc[0]
            else: selected=BASE
            for name,p in predictions(tr,va,advanced):
                z=va[['player_id','name','position','valuation_date','season_start','prior_value_m']].copy()
                z['actual_eur_m']=va[TARGET]/1e6; z['predicted_eur_m']=p
                z['cohort']=cohort; z['model']=name
                records.append(z)
                if name==selected:
                    sequential.append(z.assign(selected_model=name,model='RollingSelection'))
                print(f'{name:24} MAE={metrics(z)["mae_eur_m"]:.4f}M',flush=True)
            print('Earlier-fold selection (diagnostic):',selected,flush=True)
    pred=pd.concat(records,ignore_index=True)
    seq=pd.concat(sequential,ignore_index=True)
    pred['prior_value_band']=pd.cut(pred.prior_value_m,[0,10,25,50,100,np.inf],labels=['<10M','10-<25M','25-<50M','50-<100M','100M+'],right=False)
    agg=summarize(pred,['cohort','model']).sort_values(['cohort','mae_eur_m','model'])
    for label,name in [('prior','PriorValue'),('v2c',BASE)]:
        ref=agg.cohort.map(agg.loc[agg.model.eq(name)].set_index('cohort').mae_eur_m)
        agg[f'mae_reduction_vs_{label}_eur_m']=ref-agg.mae_eur_m
        agg[f'relative_reduction_vs_{label}_pct']=100*(ref-agg.mae_eur_m)/ref.replace(0,np.nan)
    winners=agg.groupby('cohort',sort=False).head(1).copy()
    # The pooled winners are selected on these folds; their scores are not independent tests.
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(coverage).to_csv(out/'fold_coverage.csv',index=False)
    agg.to_csv(out/'development_comparison.csv',index=False)
    winners.to_csv(out/'development_winners.csv',index=False)
    pred.to_csv(out/'development_predictions.csv',index=False)
    for key in ('season_start','position','prior_value_band'):
        summarize(pred,['cohort','model',key]).to_csv(out/f'{key}_comparison.csv',index=False)
    seq.to_csv(out/'rolling_selection_predictions.csv',index=False)
    seq_report=summarize(seq,['cohort','model'])
    seq_report.to_csv(out/'rolling_selection_comparison.csv',index=False)
    summarize(seq,['cohort','season_start','selected_model']).to_csv(out/'rolling_selection_by_season.csv',index=False)
    config={n:{'algorithm':k,'parameters':make_regressor(n).get_params()} for n,(k,_) in SPECS.items()}
    (out/'protocol.json').write_text(json.dumps({'folds':list(FOLDS),'configurations':config,'features':{'basic':CAT+BASIC+HISTORY+RECENT,'advanced':CAT+BASIC+ADV+GK+HISTORY+RECENT},'selection':'pooled development MAE; prior baseline eligible; ties broken by name; no fresh holdout','rolling_selection':'first fold V2C; later folds choose by pooled MAE on earlier development folds only; diagnostic, not independent validation of feature choices','test_used':False,'deployment_model_saved':False},indent=2,default=str),encoding='utf-8')
    print('\n=== POOLED DEVELOPMENT RESULTS ===\n'+agg.round(4).to_string(index=False))
    print('\n=== DEVELOPMENT WINNERS ===\n'+winners.round(4).to_string(index=False))
    print('\n=== EARLIER-FOLD SELECTION DIAGNOSTIC ===\n'+seq_report.round(4).to_string(index=False))
    elite=pred.loc[pred.cohort.eq('common_with_history')&pred.prior_value_m.ge(100)]
    print('\n=== COMMON COHORT: PRIOR VALUE >= EUR 100M ===\n'+(summarize(elite,['model']).round(4).to_string(index=False) if len(elite) else 'No rows'))
    print('\nSaved:',out,'\nNo fresh holdout or deployment model. V1 and earlier experiments unchanged.')
    return agg

if __name__=='__main__':
    with threadpool_limits(limits=2):
        run(load_recent(add_history(load_data()),ROOT))
