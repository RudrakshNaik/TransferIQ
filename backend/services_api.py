"""TransferIQ 0.4.0: read-only fee, contract and saved V2 SHAP services.
Save in backend/services_api.py. Run python -m backend.services_api.
Uses MySQL for valuation/prediction queries; local verified-run artifacts for
fee coefficients, contract audit and saved explanations. No live inference.
"""
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
import getpass
import json
import math

import pandas as pd
from fastapi import HTTPException, Query, Request
from sqlalchemy import create_engine, URL
import uvicorn

from . import advanced_api as advanced
from . import mysql_api as base

FEE_NOTE = ('Conditional positive reported fee scenario based on the published '
            'valuation, not a forecast of a transfer occurring. The historical '
            'training cohort used prior snapshots within 180 days of a move; '
            'paid loans may be included. No contract or wage adjustment.')
CONTRACT_NOTE = ('Separate dated archived contract audit, not live status or '
                 'historical status at the selected valuation. Listed expiry '
                 'alone cannot prove free agency. Manual evidence is not '
                 'independently verified; other signing costs may apply.')
SHAP_NOTE = ('Saved V2C SHAP contributions in EUR millions of predicted residual; '
             'the previous value is an external anchor. Not causal. Global '
             'samples contain up to 250 records per model and cohorts differ.')
CONTRACT_COLS = ['player_id','name','current_club_name','historical_target_player',
                 'listed_epl_profile','as_of_date','snapshot_date','listed_expiry_date',
                 'listed_days_to_expiry','snapshot_contract_flag','current_contract_status',
                 'verified_club_name','verified_expiry_date','verification_source_url',
                 'conventional_fee_override_eur']
FEE_SQL = '''SELECT v.player_id,p.name,c.club_name AS club,v.valuation_date,v.market_value_in_eur
FROM valuation_snapshots v JOIN players p ON p.player_id=v.player_id
JOIN clubs c ON c.club_id=v.club_id
WHERE v.player_id=:player_id AND v.valuation_date<=:cutoff
ORDER BY v.valuation_date DESC LIMIT 1'''


def need(ok, msg):
    if not ok: raise ValueError(msg)


def finite(v):
    n=float(v)
    need(math.isfinite(n),'Nonfinite numeric artifact field')
    return n


def close(a,b,atol=1e-6):
    return math.isclose(finite(a),finite(b),rel_tol=1e-9,abs_tol=atol)


def iso(v):
    if pd.isna(v): return None
    return date.fromisoformat(str(v)[:10]).isoformat()


def flag(v):
    s=str(v).lower().strip()
    need(s in ('true','false','1','0'),'Invalid boolean in artifact')
    return s in ('true','1')


def optional(v):
    return None if pd.isna(v) else str(v)


def load_contracts(root):
    d=pd.read_csv(root/'data/processed/pl_contract_status.csv',dtype={'player_id':'string'})
    need(set(CONTRACT_COLS)<=set(d),'Contract CSV schema mismatch')
    need(not d.empty and not d.player_id.isna().any() and not d.player_id.duplicated().any(),'Invalid contract keys')
    result={}
    for x in d[CONTRACT_COLS].to_dict('records'):
        pid=str(x['player_id']); base.player_key(pid)
        as_of=iso(x['as_of_date']); need(as_of is not None,'Missing audit date')
        expiry=iso(x['listed_expiry_date']); snap=iso(x['snapshot_date'])
        days=(date.fromisoformat(expiry)-date.fromisoformat(as_of)).days if expiry else None
        need((days is None and pd.isna(x['listed_days_to_expiry'])) or (days is not None and close(days,x['listed_days_to_expiry'])),'Contract day count mismatch')
        need(snap is None or snap<=as_of,'Invalid contract snapshot date')
        status=str(x['current_contract_status']); source=optional(x['verification_source_url'])
        verified_expiry=iso(x['verified_expiry_date']); verified_club=optional(x['verified_club_name'])
        manual_free=(status=='confirmed_free_agent_manual' and source is not None and source.startswith(('https://','http://')) and not verified_club and (verified_expiry is None or verified_expiry<as_of) and not pd.isna(x['conventional_fee_override_eur']) and close(x['conventional_fee_override_eur'],0))
        need(status!='confirmed_free_agent_manual' or manual_free,'Inconsistent manual free-agent record')
        need(pd.isna(x['conventional_fee_override_eur']) or manual_free,'Unsupported fee override')
        result[pid]={'player_id':pid,'name':str(x['name']),'archived_club':optional(x['current_club_name']),
                     'historical_target_player':flag(x['historical_target_player']), 'listed_epl_profile':flag(x['listed_epl_profile']),
                     'audit_as_of':as_of,'profile_snapshot_date':snap,'listed_expiry_date':expiry,
                     'listed_days_to_expiry':days,'snapshot_contract_flag':str(x['snapshot_contract_flag']),
                     'audited_contract_status':status,'verified_club_name':verified_club,'verified_expiry_date':verified_expiry,
                     'verification_source_url':source,'manual_free_agent_at_audit_date':manual_free,
                     'conventional_fee_override_eur_at_audit_date':0 if manual_free else None}
    return result


def load_fee(root):
    folder=root/'results/transfer_fee'
    meta=json.loads((folder/'validation/validation_selection.json').read_text(encoding='utf-8'))
    need(meta['winner']=='MedianFeeToValueRatio' and meta['output_unit']=='EUR millions' and meta['test_scored'] is False,'Unexpected frozen fee selection')
    ratio=finite(meta['ratio_baseline']); need(ratio>0,'Invalid fee ratio')
    report=pd.read_csv(folder/'test/test_model_comparison.csv')
    need({'evaluation','model','rows','mae_eur_m','rmse_eur_m','median_ae_eur_m','r2','mean_signed_error_eur_m'}<=set(report),'Fee report schema mismatch')
    selected=report.loc[report.evaluation.eq('selected')]
    need(len(selected)==1 and selected.iloc[0]['model']==meta['winner'],'Fee report winner mismatch')
    metrics=[]
    for r in report.to_dict('records'):
        metrics.append({k:(str(r[k]) if k in ('evaluation','model') else int(r[k]) if k=='rows' else None if pd.isna(r[k]) else finite(r[k])) for k in ['evaluation','model','rows','mae_eur_m','rmse_eur_m','median_ae_eur_m','r2','mean_signed_error_eur_m']})
    return ratio,metrics


def load_shap(root, archive):
    folder=root/'results/market_value_v2/explainability'
    keyed={(str(r.player_id),iso(r.valuation_date)):r for r in archive.itertuples(index=False)}
    local={}; global_imp={}
    for tier,col in [('basic',base.BASIC),('advanced',base.ADVANCED)]:
        d=pd.read_csv(folder/f'{tier}_local_explanations.csv',dtype={'player_id':'string'})
        features=[k for k in d if k.startswith('shap__')]
        need(bool(features) and not d.empty,'Missing SHAP contributions')
        need(not d.duplicated(['player_id','valuation_date']).any(),'Duplicate explanation keys')
        sample=[]
        for r in d.to_dict('records'):
            key=(str(r['player_id']),iso(r['valuation_date']))
            a=keyed.get(key); need(a is not None,'Unmatched SHAP archive key')
            anchor=finite(r['prior_value_m']); b=finite(r['base_residual_eur_m']); raw=finite(r['predicted_change_before_clip_eur_m']); clip=finite(r['clipping_adjustment_eur_m'])
            values={k[6:]:finite(r[k]) for k in features}; s=sum(values.values()); pred=finite(r['prediction_eur'])
            need(close(anchor*1e6,getattr(a,base.PRIOR),.1) and close(pred,getattr(a,col),.1) and close(b+s,raw) and close(s,r['shap_sum_eur_m']) and close((anchor+b+s+clip)*1e6,pred,.1) and close(clip,max(0,-(anchor+raw))), 'SHAP reconstruction or archive mismatch')
            if flag(r['in_global_sample']): sample.append(values)
            local[(tier,*key)]={'model':tier+'_V2C_90d','prior_value_eur_m':anchor,'base_residual_eur_m':b,'shap_sum_eur_m':s,'clipping_adjustment_eur_m':clip,'prediction_eur':pred,
                                 'contributions':[{'feature':k,'shap_eur_m':v} for k,v in sorted(values.items(),key=lambda item:-abs(item[1]))]}
        need(0<len(sample)<=250,'Invalid SHAP sample size')
        imp=pd.DataFrame(sample).abs().mean().sort_values(ascending=False)
        saved=pd.read_csv(folder/f'{tier}_feature_importance.csv').set_index('feature')['mean_abs_shap_eur_m']
        need(saved.index.is_unique and set(saved.index)==set(imp.index) and all(close(v,saved[k]) for k,v in imp.items()),'Global SHAP importance mismatch')
        global_imp[tier]={'sample_rows':len(sample),'features':[{'feature':k,'mean_abs_shap_eur_m':float(v)} for k,v in imp.items()]}
    return local,global_imp


def create_app(engine,root=base.ROOT,expected_counts=base.COUNTS,expected_advanced=advanced.EXPECTED):
    root=Path(root)
    app=advanced.create_app(engine,root,expected_counts,expected_advanced)
    previous=app.router.lifespan_context
    @asynccontextmanager
    async def lifespan(application):
        async with previous(application):
            application.state.contracts=load_contracts(root)
            application.state.fee_ratio,application.state.fee_metrics=load_fee(root)
            application.state.local_shap,application.state.global_shap=load_shap(root,base.archive(engine))
            print(f'Services ready: {len(application.state.contracts)} archived contracts; {len(application.state.local_shap)} saved model explanations; fee multiplier {application.state.fee_ratio:.6f}',flush=True)
            yield
    app.router.lifespan_context=lifespan
    app.version='0.4.0'; app.description+=' Includes saved SHAP, dated contract audit and conditional fee scenarios.'

    @app.get('/api/v1/players/{player_id}/fee',tags=['Transfer fees'])
    def fee(request:Request,player_id:str,as_of:date|None=None):
        cutoff=base.full_cutoff(request,as_of)
        rows=base.rows_query(request,FEE_SQL,{'player_id':base.player_key(player_id),'cutoff':cutoff})
        if not rows: raise HTTPException(404,'No valuation by selected archive date')
        r=rows[0]; value=finite(r['market_value_in_eur']); ratio=request.app.state.fee_ratio
        return {'player_id':str(r['player_id']),'name':r['name'],'club':r['club'],'valuation_date':r['valuation_date'],'archive_cutoff':cutoff,'published_value_eur':value,'ratio':ratio,'conditional_positive_fee_eur':value*ratio,'model':'MedianFeeToValueRatio','data_source':'mysql valuation + local selection metadata','note':FEE_NOTE}

    @app.get('/api/v1/fees/evaluation',tags=['Transfer fees'])
    def fee_evaluation(request:Request):
        return {'metrics':request.app.state.fee_metrics,'evaluation_type':'historical positive reported fee test','data_source':'local evaluation report','note':FEE_NOTE}

    @app.get('/api/v1/contracts',tags=['Contracts'])
    def contracts(request:Request,q:str=Query('',max_length=100),epl_only:bool=True,manual_free_only:bool=False,limit:int=Query(20,ge=1,le=100),offset:int=Query(0,ge=0)):
        all_rows=list(request.app.state.contracts.values())
        items=[r for r in all_rows if (not epl_only or r['listed_epl_profile']) and (not manual_free_only or r['manual_free_agent_at_audit_date']) and q.casefold().strip() in r['name'].casefold()]
        items.sort(key=lambda r:(r['name'].casefold(),r['player_id']))
        return {'total':len(items),'limit':limit,'offset':offset,'items':items[offset:offset+limit],'data_source':'local archived contract audit','note':CONTRACT_NOTE}

    @app.get('/api/v1/players/{player_id}/contract',tags=['Contracts'])
    def contract(request:Request,player_id:str):
        key=str(base.player_key(player_id)); row=request.app.state.contracts.get(key)
        if row is None: raise HTTPException(404,'No archived contract audit for player')
        return {'audit':row,'data_source':'local archived contract audit','note':CONTRACT_NOTE}

    @app.get('/api/v1/players/{player_id}/explanation',tags=['Explainability'])
    def explanation(request:Request,player_id:str,as_of:date|None=None):
        cutoff=base.full_cutoff(request,as_of)
        df=base.read_archive(request,'WHERE r.player_id=:player_id AND r.valuation_date<=:cutoff',{'player_id':base.player_key(player_id),'cutoff':cutoff})
        if df.empty: raise HTTPException(404,'No retrospective prediction by selected date')
        r=df.iloc[-1]; dt=iso(r.valuation_date); route=str(r.route)
        tier={'advanced_history':'advanced','basic_history':'basic'}.get(route)
        saved=request.app.state.local_shap.get((tier,str(r.player_id),dt)) if tier else None
        if saved is not None and not close(saved['prediction_eur'],r[base.V2],.1): raise HTTPException(503,'Saved explanation no longer matches prediction')
        return {'player_id':str(r.player_id),'valuation_date':dt,'route':route,'available':saved is not None,'explanation':saved,'reason':None if saved else 'v1_fallback' if tier is None else 'not_precomputed','data_source':'mysql prediction + local saved SHAP','note':SHAP_NOTE}

    @app.get('/api/v1/explanations/global',tags=['Explainability'])
    def global_shap(request:Request):
        return {'models':request.app.state.global_shap,'data_source':'local saved SHAP','note':SHAP_NOTE}
    return app


def main():
    password=getpass.getpass('MySQL password for transferiq_reader (not displayed): ')
    if not password: raise SystemExit('Password required')
    engine=create_engine(URL.create('mysql+pymysql',username='transferiq_reader',password=password,host='127.0.0.1',port=3306,database='transferiq',query={'charset':'utf8mb4'}),pool_pre_ping=True,pool_size=3,max_overflow=2,hide_parameters=True)
    uvicorn.run(create_app(engine),host='127.0.0.1',port=8000)

if __name__=='__main__': main()
