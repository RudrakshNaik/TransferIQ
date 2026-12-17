"""TransferIQ V2B: position-relative performance features, development only.
Run: python src/market_value_v2b.py
Requires market_value_v2.py and market_value_model.py in src.
No V1/V2A output is overwritten; no deployment model is saved.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var] = '2'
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

OUT = ROOT/'results'/'market_value_v2'/'position_relative'
MIN_REFERENCE = 30
MIN_MINUTES = 450
BASIC_RANK = ['appearances_365d','minutes_played_365d','goals_per90','assists_per90']
ADV_RANK = ['opta_'+s for s in ['shots_per90','shots_on_target_per90','big_chances_created_per90',
    'shot_assists_per90','dribbles_won_per90','successful_passes_per90','pass_accuracy_pct',
    'duels_won_per90','duel_success_pct','aerial_won_per90','tackles_per90',
    'interceptions_per90','clearances_per90','recoveries_per90']]
GK_RANK = ['opta_gk_'+s+'_per90' for s in ['saves','clean_sheets','goals_conceded']]
ROLES = ('Attack','Midfield','Defender','Goalkeeper')


def eligible_values(frame, feature):
    """Preserve missing values and suppress rates with little playing exposure."""
    v = pd.to_numeric(frame[feature], errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan)
    if feature.startswith('opta_gk_'):
        v = v.where(frame.position.eq('Goalkeeper') & frame.opta_gk_minutes_365d.ge(MIN_MINUTES))
    elif feature.startswith('opta_'):
        v = v.where(frame.opta_minutes_365d.ge(MIN_MINUTES))
    elif feature.endswith('_per90'):
        v = v.where(frame.minutes_played_365d.ge(MIN_MINUTES))
    return v


def position_features(train, val, advanced):
    """Fit empirical distributions on earlier-season training rows only.
    Midrank percentile = 100*(# smaller + 0.5*# equal)/# observed.
    All validation records use the same fixed training reference for the fold.
    """
    features = BASIC_RANK + (ADV_RANK+GK_RANK if advanced else [])
    train_new, val_new = {}, {}
    audit = []
    for feature in features:
        a,b = eligible_values(train,feature), eligible_values(val,feature)
        aa = pd.Series(np.nan,index=train.index,dtype=float)
        bb = pd.Series(np.nan,index=val.index,dtype=float)
        for role in ROLES:
            if feature in GK_RANK and role != 'Goalkeeper':
                continue
            tr_mask, va_mask = train.position.eq(role), val.position.eq(role)
            ref = np.sort(a.loc[tr_mask].dropna().to_numpy())
            if len(ref) >= MIN_REFERENCE:
                for values,mask,dest in [(a,tr_mask,aa),(b,va_mask,bb)]:
                    x = values.loc[mask & values.notna()]
                    left = np.searchsorted(ref,x.to_numpy(),side='left')
                    right = np.searchsorted(ref,x.to_numpy(),side='right')
                    dest.loc[x.index] = 50.0*(left+right)/len(ref)
            audit.append({'position':role,'feature':feature,'reference_rows':len(ref),
                          'validation_role_rows':int(va_mask.sum()),
                          'validation_rank_available':int(bb.loc[va_mask].notna().sum())})
        name = 'pospct_'+feature
        train_new[name], val_new[name] = aa,bb
    return (pd.concat([train,pd.DataFrame(train_new,index=train.index)],axis=1),
            pd.concat([val,pd.DataFrame(val_new,index=val.index)],axis=1),
            list(train_new),audit)


def augmented_prediction(train,val,advanced,rank_cols):
    cols = CAT+BASIC+(ADV+GK if advanced else [])+HISTORY+rank_cols
    prep = preprocess(advanced)
    def numeric():
        return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
                         ('scale',StandardScaler())])
    prep = ColumnTransformer(list(prep.transformers)+[('history',numeric(),HISTORY),('position_percentiles',numeric(),rank_cols)],remainder='drop')
    model = Pipeline([('preprocessing',prep),('regression',estimator('hgb'))])
    y = train[TARGET].to_numpy(dtype=float)/1e6-train.prior_value_m.to_numpy(dtype=float)
    model.fit(train[cols],y)
    p = model.predict(val[cols])+val.prior_value_m.to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite predictions')
    return np.maximum(p,0)


def run(df,out=OUT):
    if not df.split.isin(['train','validation']).all():
        raise ValueError('Previously viewed V1 test rows are forbidden in this development experiment.')
    df=add_history(df)
    expected=df.valuation_date.dt.year-(df.valuation_date.dt.month<7).astype(int)
    if not df.season_start.eq(expected).all():
        raise ValueError('Season/date mismatch')
    predictions,audits,coverage=[],[],[]
    for season in FOLDS:
        tr0=df[df.season_start.lt(season)]
        va0=df[df.season_start.eq(season)]
        if tr0.empty or va0.empty or tr0.valuation_date.max()>=va0.valuation_date.min():
            raise ValueError(f'Invalid temporal fold {season}')
        tr0=tr0[tr0.prior_value_m.notna()]
        va0=va0[va0.prior_value_m.notna()]
        for cohort,advanced in [('all_with_history',False),('common_with_history',True)]:
            tr=tr0[tr0.advanced_available] if advanced else tr0
            va=va0[va0.advanced_available] if advanced else va0
            if min(len(tr),len(va))<2: raise ValueError('Insufficient rows')
            a,b,cols,audit=position_features(tr,va,advanced)
            for r in audit: audits.append(dict(r,season_start=season,cohort=cohort))
            coverage.append({'season_start':season,'cohort':cohort,'train_rows':len(tr),'validation_rows':len(va),'new_features':len(cols),'validation_rows_with_any_rank':int(b[cols].notna().any(axis=1).sum())})
            print(f'\n=== {season}/{str(season+1)[-2:]} {cohort}: {len(tr)} train, {len(va)} validation, {len(cols)} new features ===',flush=True)
            configs=[('PriorValue',va.prior_value_m.to_numpy()),
                     ('V2A_HGB_change',predict_config(tr,va,'hgb',True,advanced,True)),
                     ('V2B_Position_HGB_change',augmented_prediction(a,b,advanced,cols))]
            for name,p in configs:
                z=va[['player_id','name','position','valuation_date','season_start','prior_value_m']].copy()
                z['actual_eur_m']=va[TARGET]/1e6
                z['predicted_eur_m']=p
                z['cohort'],z['model']=cohort,name
                predictions.append(z)
                print(f'{name:28} MAE={metrics(z)["mae_eur_m"]:.4f}M',flush=True)
    preds=pd.concat(predictions,ignore_index=True)
    agg=summarize(preds,['cohort','model']).sort_values(['cohort','mae_eur_m'])
    for baseline,label in [('PriorValue','prior'),('V2A_HGB_change','v2a')]:
        ref=agg[agg.model.eq(baseline)].set_index('cohort').mae_eur_m
        base=agg.cohort.map(ref)
        agg['mae_reduction_vs_'+label+'_eur_m']=base-agg.mae_eur_m
        agg['relative_reduction_vs_'+label+'_pct']=100*(base-agg.mae_eur_m)/base.replace(0,np.nan)
    for kind in ['actual','prior']:
        field='actual_eur_m' if kind=='actual' else 'prior_value_m'
        preds[kind+'_value_band']=pd.cut(preds[field],bins=[0,10,25,50,100,np.inf],labels=['<10M','10-<25M','25-<50M','50-<100M','100M+'],right=False)
    out.mkdir(parents=True,exist_ok=True)
    agg.to_csv(out/'development_comparison.csv',index=False)
    preds.to_csv(out/'development_predictions.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'position_reference_coverage.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'fold_coverage.csv',index=False)
    for key in ['season_start','position','actual_value_band','prior_value_band']:
        summarize(preds,['cohort','model',key]).to_csv(out/(key+'_comparison.csv'),index=False)
    (out/'protocol.json').write_text(json.dumps({'folds':list(FOLDS),'minimum_reference_rows':MIN_REFERENCE,'minimum_minutes_for_rates':MIN_MINUTES,'basic_percentiles':BASIC_RANK,'advanced_percentiles':ADV_RANK+GK_RANK,'reference':'row-weighted earlier-season training records of same archived broad position; midrank; no validation reference fitting','selection':'development pooled MAE','test_used':False,'deployment_model_saved':False},indent=2),encoding='utf-8')
    print('\n=== POOLED DEVELOPMENT COMPARISON ===\n'+agg.round(4).to_string(index=False))
    common=preds[preds.cohort.eq('common_with_history')]
    print('\n=== COMMON COHORT BY POSITION ===\n'+summarize(common,['position','model']).round(4).to_string(index=False))
    elite=common[common.prior_value_band.eq('100M+')]
    print('\n=== COMMON COHORT: PRIOR KNOWN VALUE >= EUR 100M ===\n'+(summarize(elite,['model']).round(4).to_string(index=False) if len(elite) else 'No records'))
    print('\nSaved:',out,'\nV1 and V2A unchanged. No fresh test evaluation or new deployment model.')
    return agg

if __name__=='__main__':
    with threadpool_limits(limits=2):
        run(load_data())
