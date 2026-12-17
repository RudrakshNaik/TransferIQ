"""TransferIQ V2G: strictly prior peer valuation changes and calendar context.
Run from project root: python src/market_value_v2g.py
Development only. No V1 test rows, deployment models or previous outputs modified.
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
from market_value_v2c import FORM, form_prediction
from market_value_v2f import load_recent

OUT=ROOT/'results'/'market_value_v2'/'market_context'
KEYS=['player_id','valuation_date']
RECENT=[c for c in FORM if c.endswith('_90d')]
WINDOWS=(90,365)
MIN_PEERS=30
MARKET=[f'market_peer_{stat}_{d}d' for d in WINDOWS for stat in ('median_log_change','share_increased')]
CALENDAR=['calendar_season_sin','calendar_season_cos']
COUNTS=[f'market_peer_count_{d}d' for d in WINDOWS]


def check_development(df):
    if (not df.split.isin(['train','validation']).all() or
        df.valuation_date.isna().any() or df.valuation_date.ge(pd.Timestamp('2024-07-01')).any() or
        df.season_start.max()>2023):
        raise ValueError('Only pre-July-2024 development records permitted')
    expected=df.valuation_date.dt.year-(df.valuation_date.dt.month<7).astype(int)
    if not df.season_start.eq(expected).all(): raise ValueError('Season/date mismatch')
    if df.player_id.isna().any() or df.duplicated(KEYS).any(): raise ValueError('Invalid player-date keys')


def market_features(df,min_peers=MIN_PEERS):
    """One latest eligible completed update per other player in each window.
    [date-window, date); same-day values excluded, current player excluded.
    Each peer's update has a strictly earlier prior value <=365 days old.
    Returns descriptive archive-relative signals, NOT a monetary inflation index.
    """
    check_development(df)
    if min_peers<1: raise ValueError('min_peers must be positive')
    df=df.reset_index(drop=True).copy()
    eligible=(df.prior_value_m.gt(0)&df.prior_gap_days.between(1,365)&
              df[TARGET].gt(0)&df.prior_date.lt(df.valuation_date))
    events=df.loc[eligible,['player_id','valuation_date',TARGET,'prior_value_m']].copy()
    events['change']=np.log(events[TARGET].astype(float)/1e6/events.prior_value_m.astype(float))
    if not np.isfinite(events.change).all(): raise ValueError('Nonfinite peer update')
    events=events.sort_values('valuation_date')
    extra=pd.DataFrame(np.nan,index=df.index,columns=MARKET+COUNTS+CALENDAR)
    for day, group in df.groupby('valuation_date',sort=True):
        # The values of all players published on this date are withheld.
        past=events.loc[events.valuation_date.lt(day)]
        for d in WINDOWS:
            peers=past.loc[past.valuation_date.ge(day-pd.Timedelta(days=d))].drop_duplicates('player_id',keep='last')
            # Fast leave-one-player-out summaries, avoiding repeated DataFrame scans.
            changes=peers.set_index('player_id').change
            full=changes.to_numpy(dtype=float)
            n=len(full); positives=int((full>0).sum())
            med=float(np.median(full)) if n>=min_peers else np.nan
            share=positives/n if n>=min_peers else np.nan
            for i,pid in zip(group.index,group.player_id):
                own=pid in changes.index
                count=n-int(own)
                extra.at[i,f'market_peer_count_{d}d']=count
                if count<min_peers: continue
                if own:
                    x=changes.drop(pid).to_numpy(dtype=float)
                    m=float(np.median(x)); s=(positives-int(changes.loc[pid]>0))/count
                else: m,s=med,share
                extra.at[i,f'market_peer_median_log_change_{d}d']=m
                extra.at[i,f'market_peer_share_increased_{d}d']=s
    # Position in the July-to-June football season, known before a valuation.
    start=pd.to_datetime(df.season_start.astype(int).astype(str)+'-07-01')
    end=pd.to_datetime((df.season_start.astype(int)+1).astype(str)+'-07-01')
    phase=2*np.pi*(df.valuation_date-start).dt.days/(end-start).dt.days
    extra[CALENDAR[0]]=np.sin(phase); extra[CALENDAR[1]]=np.cos(phase)
    return pd.concat([df,extra],axis=1)


def run(df,out=OUT):
    check_development(df)
    df=market_features(df)
    preds=[]; audit=[]
    configs=[('PriorValue',None),('V2C_90d',[]),('V2G_Calendar',CALENDAR),('V2G_PeerMarket',MARKET),('V2G_Both',MARKET+CALENDAR)]
    for season in FOLDS:
        tr=df.loc[df.season_start.lt(season)&df.prior_value_m.notna()&df.advanced_available]
        va=df.loc[df.season_start.eq(season)&df.prior_value_m.notna()&df.advanced_available]
        if min(len(tr),len(va))<2 or tr.valuation_date.max()>=va.valuation_date.min(): raise ValueError('Invalid fold')
        print(f'\n=== {season}/{str(season+1)[-2:]}: {len(tr)} train, {len(va)} validation ===',flush=True)
        audit.append({'season_start':season,'train_rows':len(tr),'validation_rows':len(va),**{f'validation_peers_{d}d_available':int(va[f'market_peer_count_{d}d'].ge(MIN_PEERS).sum()) for d in WINDOWS},**{f'train_peers_{d}d_available':int(tr[f'market_peer_count_{d}d'].ge(MIN_PEERS).sum()) for d in WINDOWS}})
        for name,cols in configs:
            p=va.prior_value_m.to_numpy() if cols is None else form_prediction(tr,va,True,RECENT+cols)
            z=va[['player_id','name','position','valuation_date','season_start','prior_value_m']].copy()
            z['actual_eur_m']=va[TARGET]/1e6; z['predicted_eur_m']=p; z['model']=name
            preds.append(z)
            print(f'{name:24} MAE={metrics(z)["mae_eur_m"]:.4f}M',flush=True)
    pred=pd.concat(preds,ignore_index=True)
    pred['prior_value_band']=pd.cut(pred.prior_value_m,[0,10,25,50,100,np.inf],labels=['<10M','10-<25M','25-<50M','50-<100M','100M+'],right=False)
    agg=summarize(pred,['model']).sort_values('mae_eur_m')
    for label,name in [('prior','PriorValue'),('v2c','V2C_90d')]:
        base=float(agg.loc[agg.model.eq(name),'mae_eur_m'].iloc[0]); delta=base-agg.mae_eur_m
        agg[f'mae_reduction_vs_{label}_eur_m']=delta
        agg[f'relative_reduction_vs_{label}_pct']=100*delta/base if base else np.nan
    out.mkdir(parents=True,exist_ok=True)
    df[KEYS+MARKET+CALENDAR+COUNTS].to_csv(out/'market_context_features.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'fold_coverage.csv',index=False)
    pred.to_csv(out/'development_predictions.csv',index=False)
    agg.to_csv(out/'development_comparison.csv',index=False)
    for key in ('season_start','position','prior_value_band'):
        summarize(pred,['model',key]).to_csv(out/f'{key}_comparison.csv',index=False)
    (out/'protocol.json').write_text(json.dumps({'folds':list(FOLDS),'market_features':MARKET,'calendar_features':CALENDAR,'minimum_other_players':MIN_PEERS,'peer_window_days':list(WINDOWS),'maximum_previous_update_gap_days':365,'peer_definition':'Latest eligible update per other player in window; all updates strictly before prediction date; current player excluded; no future data or same-day valuations','market_interpretation':'Descriptive observed valuation changes in retrospective development cohort, not inflation index; varying selection and update gaps','evaluation':'Same V2C HGB and common history/advanced cohort; sequential prior observed valuations allowed, models frozen within each fold','test_used':False,'deployment_model_saved':False},indent=2),encoding='utf-8')
    print('\n=== PEER FEATURE COVERAGE ===\n'+pd.DataFrame(audit).to_string(index=False))
    print('\n=== POOLED DEVELOPMENT RESULTS ===\n'+agg.round(4).to_string(index=False))
    elite=pred[pred.prior_value_m.ge(100)]
    print('\n=== PRIOR VALUE >= EUR 100M ===\n'+(summarize(elite,['model']).round(4).to_string(index=False) if len(elite) else 'No rows'))
    print('\nSaved:',out,'\nV1 and earlier V2 experiments unchanged. No fresh holdout or deployment model.')
    return agg


def main():
    df=load_recent(add_history(load_data()),ROOT)
    print('Calculating strictly prior peer valuation changes and season timing...',flush=True)
    run(df)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
