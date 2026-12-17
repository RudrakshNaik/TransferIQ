"""TransferIQ: freeze V2 candidates and optionally audit the previously viewed test era.
Run from the project root:
  python src/finalize_market_value_v2.py
  python src/finalize_market_value_v2.py --retrospective
Only load trusted locally generated joblib files. Neither command is a fresh test.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var] = '2'
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from market_value_model import ROOT, DATA, TARGET, CAT, BASIC, ADV, GK, load_data
from market_value_v2 import HISTORY, add_history, summarize
from market_value_v2c import recent_features, read_tm
from market_value_v2f import load_recent
from market_value_v2g import check_development
from market_value_v2h import RECENT, BASE, make_preprocessor, make_regressor

CUTOFF = pd.Timestamp('2024-07-01')
SELECTED = 'HGB_absolute_loss'
BUNDLE = ROOT/'models'/'market_value_v2_frozen.joblib'
OUT = ROOT/'results'/'market_value_v2'/'frozen_candidate'
RECENT_FILE = ROOT/'results'/'market_value_v2'/'recent_form'/'recent_form_features.csv'
KEYS = ['player_id','valuation_date']


def feature_names(advanced):
    return CAT+BASIC+(ADV+GK if advanced else [])+HISTORY+RECENT


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def fit_bundle(df):
    check_development(df)
    if df.empty or df.prior_value_m.dropna().le(0).any():
        raise ValueError('Invalid development data or prior values.')
    models={}; training={}
    for tier,advanced in [('basic',False),('advanced',True)]:
        tr=df[df.prior_value_m.notna()]
        if advanced:
            tr=tr[tr.advanced_available]
        if len(tr)<2:
            raise ValueError('Insufficient training records: '+tier)
        cols=feature_names(advanced)
        y=tr[TARGET].to_numpy(dtype=float)/1e6-tr.prior_value_m.to_numpy(dtype=float)
        training[tier]={'rows':len(tr),'players':int(tr.player_id.nunique()),'first_date':str(tr.valuation_date.min().date()),'last_date':str(tr.valuation_date.max().date()),'features':cols}
        for config in (SELECTED,BASE):
            model=Pipeline([('preprocessing',make_preprocessor(advanced)),('regression',make_regressor(config))])
            model.fit(tr[cols],y)
            models[tier+'_'+config]=model
            print(f'Fitted {tier:8} {config:20} rows={len(tr):,} inputs={len(cols)}',flush=True)
    return {'schema_version':1,'cutoff':str(CUTOFF.date()),'selected':SELECTED,'benchmark':BASE,'models':models,'training':training,'sklearn_version':sklearn.__version__,'target':'change in EUR millions from prior published valuation','training_protocol':'all eligible development observations through 2023/24; no test fitting'}


def predict_history(bundle,frame,tier,config=SELECTED):
    """Requires as-of features; returns market value in EUR, not residual."""
    prior=frame.prior_value_m.to_numpy(dtype=float)
    if not np.isfinite(prior).all() or (prior<=0).any():
        raise ValueError('History prediction requires positive prior value.')
    if tier=='advanced' and not frame.advanced_available.all():
        raise ValueError('Advanced prediction requires available Opta features.')
    cols=bundle['training'][tier]['features']
    if cols!=feature_names(tier=='advanced'):
        raise ValueError('Frozen feature schema mismatch.')
    model=bundle['models'][tier+'_'+config]
    p=np.maximum(prior+model.predict(frame[cols]),0)*1e6
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite prediction.')
    return p


def freeze():
    if BUNDLE.exists() or (OUT/'manifest.json').exists():
        raise FileExistsError('Frozen candidate already exists. Do not overwrite it; use --retrospective or explicitly version a new candidate.')
    df=load_recent(add_history(load_data()),ROOT)
    bundle=fit_bundle(df)
    # Store only fitted sklearn objects and plain metadata (no custom pickle classes).
    BUNDLE.parent.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    bundle['frozen_at_utc']=datetime.now(timezone.utc).isoformat()
    bundle['source_hashes']={'enriched_csv':sha256(DATA),'recent_features_csv':sha256(RECENT_FILE),'appearances_csv':sha256(ROOT/'data'/'raw'/'appearances.csv')}
    tmp=BUNDLE.with_suffix('.tmp')
    joblib.dump(bundle,tmp,compress=3)
    tmp.replace(BUNDLE)
    manifest={k:v for k,v in bundle.items() if k!='models'}
    manifest['bundle_sha256']=sha256(BUNDLE)
    manifest['selection']='Both cohorts: pooled development MAE winner HGB_absolute_loss; V2C retained as benchmark. Fixed before retrospective audit.'
    manifest['status']='frozen research candidate; no independent prospective validation'
    manifest['prospective_protocol']={'earliest_date':'Strictly after frozen_at_utc for prospective evaluation; post-2026-06-03 archived data alone is not prospective','requirement':'Use genuinely new, unexamined valuation observations after freezing; record cutoff, input and prediction before target publication; no refitting during evaluation; compare prior baseline and V2C on same keys; report coverage, MAE, RMSE, median AE, bias, R2, and prior-value bands.','warning':'Date alone does not guarantee an untouched or prospectively recorded observation.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('\nFrozen candidate:',BUNDLE,'\nSHA256:',manifest['bundle_sha256'])
    print('Manifest:',OUT/'manifest.json')
    print('Training complete. No test score computed. No V1 files changed.')


def load_archive():
    cols=['player_id','name','valuation_date','split',TARGET,'advanced_available',*CAT,*BASIC,*ADV,*GK]
    df=pd.read_csv(DATA,usecols=cols,dtype={'player_id':'string'})
    df['valuation_date']=pd.to_datetime(df.valuation_date,errors='raise')
    if df.valuation_date.isna().any() or not df.split.isin(['train','validation','test']).all():
        raise ValueError('Invalid dates or split.')
    flags=df.advanced_available.astype(str).str.lower()
    if not flags.isin(['true','false','1','0']).all():
        raise ValueError('Invalid advanced_available flags.')
    df['advanced_available']=flags.isin(['true','1'])
    for c in [TARGET,*BASIC,*ADV,*GK]:
        df[c]=pd.to_numeric(df[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    if df[TARGET].isna().any() or df[TARGET].le(0).any():
        raise ValueError('Invalid valuations.')
    for c in CAT:
        df[c]=df[c].astype(object).where(df[c].notna(),np.nan)
    if not df.season_start.eq(df.valuation_date.dt.year-(df.valuation_date.dt.month<7).astype(int)).all():
        raise ValueError('Season/date mismatch.')
    if not df.split.eq('test').eq(df.valuation_date.ge(CUTOFF)).all():
        raise ValueError('Unexpected test cutoff.')
    return add_history(df)


def audit_predictions(bundle,test,v1):
    """Previously viewed test era. No fitting or tuning. Sequential prior values only."""
    z=test[['player_id','name','position','club','valuation_date','season_start','advanced_available','prior_date','prior_gap_days','prior_value_m',TARGET]].copy()
    z=z.merge(v1,on=KEYS,how='left',validate='one_to_one',indicator=True)
    if not z._merge.eq('both').all() or not z[TARGET].eq(z.v1_actual_eur).all():
        raise ValueError('V1 historical prediction keys/targets do not align.')
    z=z.drop(columns=['_merge','v1_actual_eur'])
    test=test.set_index(KEYS,drop=False).loc[pd.MultiIndex.from_frame(z[KEYS])].reset_index(drop=True)
    has=test.prior_value_m.notna(); common=has & test.advanced_available
    z['prior_prediction_eur']=test.prior_value_m*1e6
    for tier,mask in [('basic',has),('advanced',common)]:
        for config in (SELECTED,BASE):
            col=tier+'_'+config+'_eur'
            z[col]=np.nan
            if mask.any():
                z.loc[mask,col]=predict_history(bundle,test.loc[mask],tier,config)
    for config in (SELECTED,BASE):
        z['hybrid_'+config+'_eur']=z.v1_prediction_eur
        z.loc[has,'hybrid_'+config+'_eur']=z.loc[has,'basic_'+config+'_eur']
        z.loc[common,'hybrid_'+config+'_eur']=z.loc[common,'advanced_'+config+'_eur']
    z['route']=np.select([common,has],['advanced_history','basic_history'],default='v1_performance_only')
    z['prior_or_v1_eur']=z.prior_prediction_eur.fillna(z.v1_prediction_eur)
    # Keep cohorts explicit; compare basic and advanced only on common keys.
    specs=[('all_records',pd.Series(True,index=z.index),['v1_prediction_eur','prior_or_v1_eur','hybrid_'+BASE+'_eur','hybrid_'+SELECTED+'_eur']),
           ('history_available',has,['prior_prediction_eur','basic_'+BASE+'_eur','basic_'+SELECTED+'_eur','hybrid_'+BASE+'_eur','hybrid_'+SELECTED+'_eur','v1_prediction_eur']),
           ('advanced_and_history',common,['prior_prediction_eur','basic_'+BASE+'_eur','basic_'+SELECTED+'_eur','advanced_'+BASE+'_eur','advanced_'+SELECTED+'_eur','v1_prediction_eur']),
           ('no_history',~has,['v1_prediction_eur'])]
    rows=[]
    for cohort,mask,names in specs:
        for name in names:
            if not mask.any(): continue
            g=z.loc[mask,['player_id','valuation_date','season_start','position','prior_value_m',TARGET,name]].copy()
            g['cohort']=cohort; g['model']=name.removesuffix('_eur'); g['actual_eur_m']=g.pop(TARGET)/1e6; g['predicted_eur_m']=g.pop(name)/1e6
            if not np.isfinite(g.predicted_eur_m).all(): raise ValueError('Missing cohort predictions.')
            rows.append(g)
    long=pd.concat(rows,ignore_index=True)
    long['prior_value_band']=pd.cut(long.prior_value_m,[0,10,25,50,100,np.inf],labels=['<10M','10-<25M','25-<50M','50-<100M','100M+'],right=False)
    return z,long


def retrospective():
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    if sha256(BUNDLE)!=manifest['bundle_sha256']:
        raise ValueError('Frozen bundle hash mismatch.')
    bundle=joblib.load(BUNDLE)
    if bundle['sklearn_version']!=sklearn.__version__:
        raise ValueError('Use the sklearn version used to freeze the bundle.')
    if sha256(DATA)!=bundle['source_hashes']['enriched_csv'] or sha256(RECENT_FILE)!=bundle['source_hashes']['recent_features_csv'] or sha256(ROOT/'data'/'raw'/'appearances.csv')!=bundle['source_hashes']['appearances_csv']:
        raise ValueError('Historical input files changed since freezing. Do not silently replace the audit archive.')
    df=load_archive(); test=df[df.split.eq('test')].copy().reset_index(drop=True)
    print('Rebuilding recent form for the previously viewed test era...',flush=True)
    test=recent_features(test,read_tm(set(test.player_id)))
    p=ROOT/'results'/'market_value'/'test'/'test_predictions.csv'
    v1=pd.read_csv(p,usecols=KEYS+[TARGET,'hybrid_prediction_eur'],dtype={'player_id':'string'})
    v1['valuation_date']=pd.to_datetime(v1.valuation_date,errors='raise')
    v1=v1.rename(columns={TARGET:'v1_actual_eur','hybrid_prediction_eur':'v1_prediction_eur'})
    z,long=audit_predictions(bundle,test,v1)
    out=OUT/'retrospective'; out.mkdir(parents=True,exist_ok=True)
    report=summarize(long,['cohort','model']).sort_values(['cohort','mae_eur_m'])
    z.to_csv(out/'predictions.csv',index=False)
    report.to_csv(out/'comparison.csv',index=False)
    for key in ('season_start','position','prior_value_band'):
        summarize(long,['cohort','model',key]).to_csv(out/f'{key}_comparison.csv',index=False)
    route=z.route.value_counts().rename_axis('route').reset_index(name='rows')
    route.to_csv(out/'routing_coverage.csv',index=False)
    print('\n=== ROUTING COVERAGE ===\n'+route.to_string(index=False))
    print('\n=== RETROSPECTIVE RESULTS — NOT A FRESH TEST ===\n'+report.round(4).to_string(index=False))
    elite=long[long.cohort.eq('advanced_and_history')&long.prior_value_m.ge(100)]
    if len(elite): print('\n=== PRIOR VALUE >= EUR 100M (MATCHED COHORT) ===\n'+summarize(elite,['model']).round(4).to_string(index=False))
    print('\nSaved:',out,'\nNo fitting or model selection performed. V1 and frozen model unchanged.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrospective',action='store_true',help='Audit frozen candidate against already viewed historical test era; not independent.')
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        retrospective() if args.retrospective else freeze()
