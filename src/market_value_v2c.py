"""TransferIQ V2C: test short-window EPL form without changing V1 or V2A.
Run: python src/market_value_v2c.py
Uses existing processed valuations and raw Transfermarkt appearances.
Only development seasons 2017/18–2023/24; no deployment model or test scores.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='2'
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from market_value_model import ROOT, TARGET, CAT, BASIC, ADV, GK, load_data, preprocess
from market_value_v2 import FOLDS, HISTORY, add_history, estimator, predict_config, metrics, summarize
from advanced_data_preprocessing import read_tm

OUT=ROOT/'results'/'market_value_v2'/'recent_form'
WINDOWS=(90,180)
STATS=('appearances','minutes','goals','assists','goals_per90','assists_per90')
FORM=[f'form_{s}_{d}d' for d in WINDOWS for s in STATS]
KEYS=['player_id','valuation_date']


def recent_features(df, matches):
    """Positive-minute recorded EPL appearances in [valuation-d, valuation).
    No appearances: zero counts, undefined rates. Unknown event counts on a
    recorded appearance remain unknown, rather than being filled with zero.
    """
    base=df[KEYS].copy()
    base['player_id']=base.player_id.astype(str)
    m=matches.copy()
    m['player_id']=m.player_id.astype(str)
    m['date']=pd.to_datetime(m.date,utc=True,errors='raise').dt.tz_localize(None).dt.normalize()
    base['valuation_date']=pd.to_datetime(base.valuation_date,utc=True,errors='raise').dt.tz_localize(None).dt.normalize()
    m=m[m.date.lt(base.valuation_date.max()) & m.minutes_played.gt(0)]
    if m.date.isna().any() or m.duplicated(['player_id','date']).any():
        raise ValueError('Missing or duplicate playing dates')
    groups={k:g.sort_values('date') for k,g in m.groupby('player_id')}
    rows=[]
    for r in base.itertuples(index=False):
        g=groups.get(r.player_id)
        row={}
        for d in WINDOWS:
            w=g.loc[g.date.ge(r.valuation_date-pd.Timedelta(days=d)) & g.date.lt(r.valuation_date)] if g is not None else m.iloc[:0]
            n=len(w)
            minutes=float(w.minutes_played.sum())
            vals={'appearances':n,'minutes':minutes}
            for s in ('goals','assists'):
                a=pd.to_numeric(w[s],errors='coerce')
                count=float(a.sum()) if a.notna().all() and a.ge(0).all() else np.nan
                vals[s]=count
                vals[s+'_per90']=90*count/minutes if minutes>0 else np.nan
            row.update({f'form_{s}_{d}d':v for s,v in vals.items()})
        rows.append(row)
    extra=pd.DataFrame(rows,index=df.index,columns=FORM)
    if not extra.form_appearances_90d.le(extra.form_appearances_180d).all():
        raise ValueError('Nested appearance windows inconsistent')
    if not extra.form_minutes_90d.le(extra.form_minutes_180d).all():
        raise ValueError('Nested minute windows inconsistent')
    return pd.concat([df,extra],axis=1)


def form_prediction(train,val,advanced,cols):
    def numeric():
        return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())])
    prep=ColumnTransformer(list(preprocess(advanced).transformers)+[('history',numeric(),HISTORY),('recent_form',numeric(),cols)],remainder='drop')
    model=Pipeline([('preprocessing',prep),('regression',estimator('hgb'))])
    features=CAT+BASIC+(ADV+GK if advanced else [])+HISTORY+cols
    y=train[TARGET].to_numpy(dtype=float)/1e6-train.prior_value_m.to_numpy(dtype=float)
    model.fit(train[features],y)
    p=model.predict(val[features])+val.prior_value_m.to_numpy(dtype=float)
    if not np.isfinite(p).all(): raise ValueError('Nonfinite recent-form predictions')
    return np.maximum(p,0)


def run(df,matches,out=OUT):
    if not df.split.isin(['train','validation']).all() or df.season_start.max()>2023:
        raise ValueError('V1 test rows forbidden in development')
    df=recent_features(add_history(df),matches)
    expected=df.valuation_date.dt.year-(df.valuation_date.dt.month<7).astype(int)
    if not df.season_start.eq(expected).all(): raise ValueError('Season/date mismatch')
    records=[]; audits=[]
    for season in FOLDS:
        tr0=df[df.season_start.lt(season)]; va0=df[df.season_start.eq(season)]
        if tr0.empty or va0.empty or tr0.valuation_date.max()>=va0.valuation_date.min(): raise ValueError('Invalid fold')
        tr0=tr0[tr0.prior_value_m.notna()]; va0=va0[va0.prior_value_m.notna()]
        for cohort,advanced in [('all_with_history',False),('common_with_history',True)]:
            tr=tr0[tr0.advanced_available] if advanced else tr0
            va=va0[va0.advanced_available] if advanced else va0
            if min(len(tr),len(va))<2: raise ValueError('Insufficient rows')
            print(f'\n=== {season}/{str(season+1)[-2:]} {cohort}: {len(tr)} train, {len(va)} validation ===',flush=True)
            audits.append(dict(season_start=season,cohort=cohort,train_rows=len(tr),validation_rows=len(va),no_recorded_90d_minutes=int(va.form_minutes_90d.eq(0).sum()),no_recorded_180d_minutes=int(va.form_minutes_180d.eq(0).sum())))
            for name,cols in [('PriorValue',[]),('V2A_HGB_change',[]),('V2C_90d_HGB_change',[c for c in FORM if c.endswith('_90d')]),('V2C_180d_HGB_change',[c for c in FORM if c.endswith('_180d')]),('V2C_Both_HGB_change',FORM)]:
                if name=='PriorValue': p=va.prior_value_m.to_numpy()
                elif name=='V2A_HGB_change': p=predict_config(tr,va,'hgb',True,advanced,True)
                else: p=form_prediction(tr,va,advanced,cols)
                z=va[['player_id','name','position','valuation_date','season_start','prior_value_m']].copy()
                z['actual_eur_m']=va[TARGET]/1e6; z['predicted_eur_m']=p
                z['cohort']=cohort; z['model']=name
                records.append(z)
                print(f'{name:28} MAE={metrics(z)["mae_eur_m"]:.4f}M',flush=True)
    preds=pd.concat(records,ignore_index=True)
    agg=summarize(preds,['cohort','model']).sort_values(['cohort','mae_eur_m'])
    for label,name in [('prior','PriorValue'),('v2a','V2A_HGB_change')]:
        base=agg.cohort.map(agg[agg.model.eq(name)].set_index('cohort').mae_eur_m)
        agg[f'mae_reduction_vs_{label}_eur_m']=base-agg.mae_eur_m
        agg[f'relative_reduction_vs_{label}_pct']=100*(base-agg.mae_eur_m)/base.replace(0,np.nan)
    for label,key in [('prior','prior_value_m'),('actual','actual_eur_m')]:
        preds[label+'_value_band']=pd.cut(preds[key],bins=[0,10,25,50,100,np.inf],labels=['<10M','10-<25M','25-<50M','50-<100M','100M+'],right=False)
    out.mkdir(parents=True,exist_ok=True)
    df[KEYS+FORM].to_csv(out/'recent_form_features.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'fold_coverage.csv',index=False)
    agg.to_csv(out/'development_comparison.csv',index=False)
    preds.to_csv(out/'development_predictions.csv',index=False)
    for key in ('season_start','position','prior_value_band','actual_value_band'):
        summarize(preds,['cohort','model',key]).to_csv(out/(key+'_comparison.csv'),index=False)
    (out/'protocol.json').write_text(json.dumps({'folds':list(FOLDS),'features':FORM,'windows':'[valuation date minus days, valuation date); positive-minute recorded EPL games only','reference':'same V2A residual HGB and cohorts; no V2B percentiles','missing':'zero recorded appearances/counts for empty window; undefined rates or missing event counts retained','selection':'pooled development MAE','test_used':False,'deployment_model_saved':False},indent=2),encoding='utf-8')
    print('\n=== RECENT FORM COVERAGE ===\n'+pd.DataFrame(audits).to_string(index=False))
    print('\n=== POOLED DEVELOPMENT COMPARISON ===\n'+agg.round(4).to_string(index=False))
    common=preds[preds.cohort.eq('common_with_history')]
    elite=common[common.prior_value_band.eq('100M+')]
    print('\n=== COMMON COHORT: PRIOR VALUE >= EUR 100M ===\n'+(summarize(elite,['model']).round(4).to_string(index=False) if len(elite) else 'No records'))
    print('\nSaved:',out,'\nV1, V2A and V2B unchanged. No fresh test or deployment model.')
    return agg

if __name__=='__main__':
    with threadpool_limits(limits=2):
        data=load_data()
        print('Reading recorded positive-minute EPL appearances in batches...',flush=True)
        matches=read_tm(set(data.player_id))
        print('Calculating 90-day and 180-day historical performance windows...',flush=True)
        run(data,matches)
