"""TransferIQ: retrospective V2C explanations and dashboard-ready policy.
Run from project root: python src/explain_market_value_v2.py
Uses frozen locally generated models only. No training, no fresh test.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var] = '2'
import json
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
from threadpoolctl import threadpool_limits
from finalize_market_value_v2 import (ROOT, DATA, TARGET, CAT, BUNDLE, OUT as FROZEN,
    RECENT_FILE, BASE, KEYS, sha256, load_archive, recent_features, read_tm,
    predict_history)

OUT = ROOT/'results'/'market_value_v2'/'explainability'
CASES = ('Erling Haaland','Mohamed Salah','Bukayo Saka','Cole Palmer')
MAX_SAMPLE = 250


def explain_pipeline(model, X, prior):
    """Grouped exact tree SHAP for residual in EUR millions, not full value."""
    prep = model.named_steps['preprocessing']
    reg = model.named_steps['regression']
    Z = np.asarray(prep.transform(X), dtype=float)
    explainer = shap.TreeExplainer(reg, feature_perturbation='tree_path_dependent')
    exp = explainer(Z)
    values = np.asarray(exp.values, dtype=float)
    base = np.broadcast_to(np.asarray(exp.base_values,dtype=float).reshape(-1), (len(X),))
    raw = np.asarray(model.predict(X),dtype=float)
    if values.shape != Z.shape or not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError('Invalid SHAP output')
    np.testing.assert_allclose(base+values.sum(axis=1),raw,rtol=1e-5,atol=1e-5)
    grouped = pd.DataFrame(0.0,index=X.index,columns=X.columns)
    for i,name in enumerate(prep.get_feature_names_out()):
        block,col=name.split('__',1)
        if block=='category':
            candidates=[f for f in CAT if col.startswith(f+'_')]
            if len(candidates)!=1:
                raise ValueError('Cannot identify category: '+name)
            feature=candidates[0]
        else:
            feature=col.removeprefix('missingindicator_')
        if feature not in grouped.columns:
            raise ValueError('Unrecognized transformed feature: '+name)
        grouped[feature]+=values[:,i]
    np.testing.assert_allclose(base+grouped.sum(axis=1),raw,rtol=1e-5,atol=1e-5)
    before_clip=np.asarray(prior,dtype=float)+raw
    clip=np.maximum(-before_clip,0)
    pred=before_clip+clip
    return grouped,base,raw,clip,pred


def load_verified():
    manifest=json.loads((FROZEN/'manifest.json').read_text(encoding='utf-8'))
    if sha256(BUNDLE)!=manifest['bundle_sha256']:
        raise ValueError('Frozen bundle hash mismatch')
    bundle=joblib.load(BUNDLE) # trusted locally trained artifact only
    if bundle['sklearn_version']!=sklearn.__version__:
        raise ValueError('Use the sklearn version used to train the bundle')
    for key,path in {'enriched_csv':DATA,'recent_features_csv':RECENT_FILE,
                     'appearances_csv':ROOT/'data'/'raw'/'appearances.csv'}.items():
        if sha256(path)!=bundle['source_hashes'][key]:
            raise ValueError('Original source changed: '+key)
    return manifest,bundle


def run(bundle, frame, audit, out=OUT):
    out.mkdir(parents=True,exist_ok=True)
    if frame.duplicated(KEYS).any() or audit.duplicated(KEYS).any():
        raise ValueError('Duplicate player/date keys')
    keep=['player_id','valuation_date',TARGET,'route','v1_prediction_eur','prior_prediction_eur',
          'basic_'+BASE+'_eur','advanced_'+BASE+'_eur','hybrid_'+BASE+'_eur']
    z=frame.merge(audit[keep],on=KEYS,how='outer',suffixes=('','_audit'),validate='one_to_one',indicator=True)
    if not z._merge.eq('both').all() or not z[TARGET].eq(z[TARGET+'_audit']).all():
        raise ValueError('Archive and retrospective audit keys or targets differ')
    z=z.drop(columns=['_merge',TARGET+'_audit']).reset_index(drop=True)
    has=z.prior_value_m.notna(); common=has & z.advanced_available
    expected=np.select([common,has],['advanced_history','basic_history'],default='v1_performance_only')
    if not np.array_equal(expected,z.route.to_numpy()):
        raise ValueError('Saved routes differ from rebuilt routes')
    np.testing.assert_allclose(z.loc[has,'prior_prediction_eur'],z.loc[has,'prior_value_m']*1e6)
    # Verify all routed V2 predictions against the frozen audit, not only the sample.
    for tier,mask in [('basic',has),('advanced',common)]:
        if mask.any():
            p=predict_history(bundle,z.loc[mask],tier,BASE)
            np.testing.assert_allclose(p,z.loc[mask,tier+'_'+BASE+'_eur'],rtol=1e-8,atol=.01)
    route_value=z['v1_prediction_eur'].copy()
    route_value.loc[has]=z.loc[has,'basic_'+BASE+'_eur']
    route_value.loc[common]=z.loc[common,'advanced_'+BASE+'_eur']
    np.testing.assert_allclose(route_value,z['hybrid_'+BASE+'_eur'],rtol=1e-8,atol=.01)
    # All latest matching players, not chosen by error. Ambiguity is reported.
    cases=[]
    for name in CASES:
        g=z[z.name.astype(str).str.casefold().eq(name.casefold())]
        if g.empty or g.player_id.nunique()!=1:
            print('Case missing or ambiguous:',name,flush=True); continue
        cases.append(g.sort_values('valuation_date').index[-1])
    report_cols=['player_id','name','club','position','valuation_date','prior_date','route',TARGET,
                 'prior_prediction_eur','v1_prediction_eur','basic_'+BASE+'_eur',
                 'advanced_'+BASE+'_eur','hybrid_'+BASE+'_eur']
    display=z.loc[:,report_cols].copy()
    display['v2_hybrid_abs_error_eur']=(display['hybrid_'+BASE+'_eur']-display[TARGET]).abs()
    display['v1_abs_error_eur']=(display.v1_prediction_eur-display[TARGET]).abs()
    display.to_csv(out/'dashboard_retrospective_predictions.csv',index=False)
    case_report=display.loc[cases].copy()
    case_report.to_csv(out/'named_player_comparison.csv',index=False)
    print('\n=== LATEST HISTORICAL NAMED PLAYER RECORDS ===')
    print(case_report[['name','valuation_date','route',TARGET,'prior_prediction_eur','v1_prediction_eur','hybrid_'+BASE+'_eur']].to_string(index=False))
    for tier,mask in [('basic',has),('advanced',common)]:
        if not mask.any(): continue
        eligible=z.loc[mask]
        sample=eligible.sample(n=min(MAX_SAMPLE,len(eligible)),random_state=42).index
        # Add named cases to local explanations but not global sample averages.
        indices=sample.union(pd.Index([i for i in cases if mask.loc[i]]))
        f=z.loc[indices]; cols=bundle['training'][tier]['features']; X=f[cols]
        model=bundle['models'][tier+'_'+BASE]
        grouped,base,raw,clip,pred=explain_pipeline(model,X,f.prior_value_m)
        np.testing.assert_allclose(pred*1e6,f[tier+'_'+BASE+'_eur'],rtol=1e-8,atol=.01)
        meta=f[['player_id','name','position','valuation_date','prior_value_m']].copy()
        meta['base_residual_eur_m']=base; meta['predicted_change_before_clip_eur_m']=raw
        meta['clipping_adjustment_eur_m']=clip; meta['prediction_eur']=pred*1e6
        meta['shap_sum_eur_m']=grouped.sum(axis=1)
        meta['in_global_sample']=meta.index.isin(sample)
        pd.concat([meta,grouped.add_prefix('shap__')],axis=1).to_csv(out/f'{tier}_local_explanations.csv',index=False)
        imp=grouped.loc[sample].abs().mean().sort_values(ascending=False).rename('mean_abs_shap_eur_m').rename_axis('feature').reset_index()
        imp.to_csv(out/f'{tier}_feature_importance.csv',index=False)
        details=[]
        for i in cases:
            if i not in grouped.index: continue
            for feature in grouped.loc[i].abs().nlargest(12).index:
                details.append({**meta.loc[i].to_dict(),'feature':feature,'input_value':X.loc[i,feature],'shap_eur_m':grouped.loc[i,feature]})
        pd.DataFrame(details,columns=list(meta.columns)+['feature','input_value','shap_eur_m']).to_csv(out/f'{tier}_named_player_contributions.csv',index=False)
        print(f'\n=== {tier.upper()} V2C: {len(sample)} sampled rows ===')
        print(imp.head(12).round(5).to_string(index=False))
        print('Maximum SHAP additivity residual (EUR M):',float(np.max(np.abs(base+grouped.sum(axis=1)-raw))))
    return display


def main():
    manifest,bundle=load_verified()
    archive=load_archive(); test=archive.loc[archive.split.eq('test')].copy().reset_index(drop=True)
    print('Rebuilding historical recent-form features...',flush=True)
    test=recent_features(test,read_tm(set(test.player_id)))
    audit_path=FROZEN/'retrospective'/'predictions.csv'
    audit=pd.read_csv(audit_path,dtype={'player_id':'string'})
    audit['valuation_date']=pd.to_datetime(audit.valuation_date,errors='raise')
    run(bundle,test,audit)
    policy={'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'bundle_sha256':manifest['bundle_sha256'],'retrospective_predictions_sha256':sha256(audit_path),
            'dashboard_candidate':BASE,'selection_note':'Post-hoc provisional choice after viewing retrospective V1 test era; not independent model selection.',
            'routing':'advanced V2C if history and advanced coverage; basic V2C if history only; otherwise V1 performance estimate (not next valuation forecast).',
            'prospective_note':'Keep all four frozen models unchanged; pre-record predictions and chosen policy before new targets publish. No prospective score claimed.',
            'explanation_units':'EUR millions of predicted residual; prior value is external anchor; base + SHAP sum + prior + clipping = final value.',
            'sample':'Up to 250 seeded retrospective records per eligible model; named cases additional; descriptive, not causal.',
            'model_refitted':False}
    (OUT/'dashboard_policy.json').write_text(json.dumps(policy,indent=2),encoding='utf-8')
    print('\nSaved:',OUT,'\nNo training, no fresh evaluation, and no frozen bundle changes.')

if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
