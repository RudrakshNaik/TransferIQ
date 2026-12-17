"""TransferIQ V2D/E: matched-cohort ablation of Understat xG and xA.
Run from project root: python src/market_value_v2de.py
Only 2017/18–2023/24 development valuations. No deployment model is saved.
Uses the existing retrospective identity mapping; no future match events enter windows.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='2'
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from market_value_model import ROOT, TARGET, load_data
from market_value_v2 import FOLDS, add_history, metrics, summarize
from market_value_v2c import recent_features, form_prediction, FORM
from advanced_data_preprocessing import read_tm

OUT=ROOT/'results'/'market_value_v2'/'expected_performance'
ALIGNED=ROOT/'data'/'processed'/'understat_aligned_matches.csv'
MAPPING=ROOT/'data'/'processed'/'understat_player_mapping.csv'
KEYS=['player_id','valuation_date']
WINDOWS=(90,365)
MIN_COVERAGE=.90
FORM90=[c for c in FORM if c.endswith('_90d')]
XG=[f'us_{s}_{d}d' for d in WINDOWS for s in ('xg','xg_per90','goals_minus_xg')]
XA=[f'us_{s}_{d}d' for d in WINDOWS for s in ('xa','xa_per90','assists_minus_xa')]
EVENTS=['time','goals_us','assists_us','x_g','x_a']


def date_only(s):
    return pd.to_datetime(s,utc=True,errors='raise').dt.tz_localize(None).dt.normalize()


def join_matches(tm,us,cutoff):
    """Denominator includes ALL recorded TM EPL appearances, not only shared fixtures."""
    t=tm[['player_id','date','minutes_played']].copy()
    u=us[['player_id','date','minutes_played',*EVENTS]].copy().rename(columns={'minutes_played':'aligned_tm_minutes'})
    for d in (t,u):
        d['player_id']=d.player_id.astype(str)
        d['date']=date_only(d.date)
        d.drop(d.index[d.date.ge(cutoff)],inplace=True)
        if d.date.isna().any() or d.duplicated(['player_id','date']).any():
            raise ValueError('Missing or duplicate player-date keys; inspect alignment.')
    for k in ['minutes_played']: t[k]=pd.to_numeric(t[k],errors='coerce')
    for k in ['aligned_tm_minutes',*EVENTS]: u[k]=pd.to_numeric(u[k],errors='coerce')
    t=t[t.minutes_played.gt(0)].copy()
    if not np.isfinite(t.minutes_played).all(): raise ValueError('Invalid TM minutes')
    z=t.merge(u,on=['player_id','date'],how='left',validate='one_to_one',indicator=True)
    # The upstream match was exact player+fixture+club; here reattach its verified payload
    # to the all-appearance denominator and confirm the same TM minutes.
    z['usable']=z['_merge'].eq('both') & z.minutes_played.eq(z.aligned_tm_minutes) & np.isfinite(z[EVENTS]).all(axis=1) & z[EVENTS].ge(0).all(axis=1) & z.time.gt(0)
    print(f'Development lookback TM rows: {len(z):,}; aligned: {z._merge.eq("both").sum():,}; usable: {z.usable.sum():,}')
    print(f'Aligned TM minute disagreements: {(z._merge.eq("both") & ~z.minutes_played.eq(z.aligned_tm_minutes)).sum():,}')
    return z


def expected_features(df,joined,mapped_ids):
    groups={k:g.sort_values('date') for k,g in joined.groupby('player_id')}
    rows=[]
    for r in df[KEYS].itertuples(index=False):
        g=groups.get(str(r.player_id),joined.iloc[:0]); mapped=str(r.player_id) in mapped_ids
        row={'us_identity_mapped':mapped}
        for d in WINDOWS:
            w=g[g.date.ge(r.valuation_date-pd.Timedelta(days=d)) & g.date.lt(r.valuation_date)]
            ok=w[w.usable]; n=len(w); m=float(w.minutes_played.sum())
            mc=len(ok)/n if n else np.nan
            pc=float(ok.minutes_played.sum())/m if m>0 else np.nan
            good=bool(mapped and n>0 and mc>=MIN_COVERAGE and pc>=MIN_COVERAGE)
            row.update({f'us_expected_matches_{d}d':n,f'us_matched_matches_{d}d':len(ok),
                        f'us_match_coverage_{d}d':mc,f'us_minute_coverage_{d}d':pc,
                        f'us_window_usable_{d}d':good})
            vals={s:np.nan for s in ('xg','xg_per90','goals_minus_xg','xa','xa_per90','assists_minus_xa')}
            if good:
                # Use Understat minutes and events on exactly the same matched appearances.
                # No scaling up of observed sums or filling unmatched events with zero.
                xg=float(ok.x_g.sum()); xa=float(ok.x_a.sum()); mins=float(ok.time.sum())
                vals.update(xg=xg,xg_per90=90*xg/mins,goals_minus_xg=float(ok.goals_us.sum())-xg,
                            xa=xa,xa_per90=90*xa/mins,assists_minus_xa=float(ok.assists_us.sum())-xa)
            row.update({f'us_{s}_{d}d':v for s,v in vals.items()})
        # Empty 90-day windows retain undefined metrics; they do not imply missing annual coverage.
        row['us_available']=row['us_window_usable_365d'] and (row['us_window_usable_90d'] or row['us_expected_matches_90d']==0)
        if not row['us_available']:
            row.update({k:np.nan for k in XG+XA})
        rows.append(row)
    extra=pd.DataFrame(rows,index=df.index)
    return pd.concat([df,extra],axis=1)


def run(df,tm,us,mapped_ids,out=OUT):
    if not df.split.isin(['train','validation']).all() or df.season_start.max()>2023:
        raise ValueError('V1 test data forbidden in development')
    df=recent_features(add_history(df),tm)
    expected=df.valuation_date.dt.year-(df.valuation_date.dt.month<7).astype(int)
    if not df.season_start.eq(expected).all(): raise ValueError('Season/date mismatch')
    df=expected_features(df,join_matches(tm,us,df.valuation_date.max()),mapped_ids)
    records=[]; audits=[]
    configs=[('PriorValue',[]),('V2C_90d',FORM90),('V2D_xG',FORM90+XG),('V2E_xA',FORM90+XA),('V2DE_xG_xA',FORM90+XG+XA)]
    for season in FOLDS:
        tr0=df[df.season_start.lt(season)]; va0=df[df.season_start.eq(season)]
        if tr0.empty or va0.empty or tr0.valuation_date.max()>=va0.valuation_date.min(): raise ValueError('Invalid fold')
        tr0=tr0[tr0.prior_value_m.notna() & tr0.advanced_available]
        va0=va0[va0.prior_value_m.notna() & va0.advanced_available]
        tr=tr0[tr0.us_available]; va=va0[va0.us_available]
        if min(len(tr),len(va))<2: raise ValueError(f'Insufficient eligible records: {season}')
        audits.append(dict(season_start=season,base_train_rows=len(tr0),eligible_train_rows=len(tr),base_validation_rows=len(va0),eligible_validation_rows=len(va),validation_fraction=len(va)/len(va0),mapped_validation_rows=int(va0.us_identity_mapped.sum()),annual_usable_validation_rows=int(va0.us_window_usable_365d.sum()),empty_recent_eligible_rows=int(va.us_expected_matches_90d.eq(0).sum())))
        print(f'\n=== {season}/{str(season+1)[-2:]}: {len(tr)}/{len(tr0)} train, {len(va)}/{len(va0)} validation ===',flush=True)
        for name,cols in configs:
            p=va.prior_value_m.to_numpy() if name=='PriorValue' else form_prediction(tr,va,True,cols)
            z=va[['player_id','name','position','valuation_date','season_start','prior_value_m']].copy()
            z['actual_eur_m']=va[TARGET]/1e6; z['predicted_eur_m']=p; z['model']=name
            records.append(z)
            print(f'{name:22} MAE={metrics(z)["mae_eur_m"]:.4f}M',flush=True)
    preds=pd.concat(records,ignore_index=True)
    agg=summarize(preds,['model']).sort_values('mae_eur_m')
    for label,name in [('prior','PriorValue'),('v2c','V2C_90d')]:
        base=float(agg.loc[agg.model.eq(name),'mae_eur_m'].iloc[0])
        agg[f'mae_reduction_vs_{label}_eur_m']=base-agg.mae_eur_m
        agg[f'relative_reduction_vs_{label}_pct']=100*(base-agg.mae_eur_m)/base if base else np.nan
    preds['prior_value_band']=pd.cut(preds.prior_value_m,[0,10,25,50,100,np.inf],right=False,labels=['<10M','10-<25M','25-<50M','50-<100M','100M+'])
    out.mkdir(parents=True,exist_ok=True)
    df[KEYS+[c for c in df if c.startswith('us_')]].to_csv(out/'understat_rolling_features.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'fold_coverage.csv',index=False)
    agg.to_csv(out/'development_comparison.csv',index=False)
    preds.to_csv(out/'development_predictions.csv',index=False)
    for k in ['season_start','position','prior_value_band']:
        summarize(preds,['model',k]).to_csv(out/f'{k}_comparison.csv',index=False)
    (out/'protocol.json').write_text(json.dumps({'folds':list(FOLDS),'windows':list(WINDOWS),'minimum_match_and_tm_minute_coverage':MIN_COVERAGE,'xg_features':XG,'xa_features':XA,'reference_features':FORM90,'cohort':'prior valuation + Opta available + eligible Understat annual and recent windows; same cohort and HGB configuration for every model','empty_90d':'metrics undefined; allowed if annual coverage passes','unmatched':'not counted as zero; totals are observed matched sums','identity':'retrospective; provider historical model vintage not verified','test_used':False,'deployment_model_saved':False},indent=2),encoding='utf-8')
    print('\n=== UNDERSTAT WINDOW COVERAGE ===\n'+pd.DataFrame(audits).round(4).to_string(index=False))
    print('\n=== POOLED MATCHED-COHORT DEVELOPMENT RESULTS ===\n'+agg.round(4).to_string(index=False))
    elite=preds[preds.prior_value_m.ge(100)]
    print('\n=== PRIOR VALUE >= EUR 100M ===\n'+(summarize(elite,['model']).round(4).to_string(index=False) if len(elite) else 'No records'))
    print('\nSaved:',out,'\nV1 and previous V2 experiments unchanged. No fresh holdout or deployment model.')
    return agg

if __name__=='__main__':
    with threadpool_limits(limits=2):
        df=load_data()
        print('Reading aligned Understat appearances...',flush=True)
        us=pd.read_csv(ALIGNED,usecols=['player_id','date','minutes_played',*EVENTS],dtype={'player_id':'string'})
        mapping=pd.read_csv(MAPPING,usecols=['transfermarkt_id'],dtype={'transfermarkt_id':'string'})
        print('Reading all recorded positive-minute Transfermarkt EPL appearances in batches...',flush=True)
        tm=read_tm(set(df.player_id))
        run(df,tm,us,set(mapping.transfermarkt_id.dropna().astype(str)))
