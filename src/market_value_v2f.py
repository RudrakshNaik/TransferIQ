"""TransferIQ V2F: dated club competition exposure and title-campaign participation.
Run from project root: python src/market_value_v2f.py
Development only; no deployment model or changes to previous experiments.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='2'
import json
import re
import unicodedata
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from market_value_model import ROOT, TARGET, load_data
from market_value_v2 import FOLDS, add_history, metrics, summarize
from market_value_v2c import FORM, form_prediction
from inspect_achievement_data import CUTOFF, CHUNK, dates

OUT=ROOT/'results'/'market_value_v2'/'club_achievements'
KEYS=['player_id','valuation_date']
RECENT=[c for c in FORM if c.endswith('_90d')]
# Explicit competition allowlists. Unknown codes, qualifiers and national teams excluded.
GROUPS={
    'ucl': {'CL'}, 'uel': {'EL'},
    'other_leagues': {'ES1','FR1','IT1','L1','NL1','BE1','PO1','TR1','SC1','DK1','GR1','RU1','UKR1'},
    'domestic_cups': {'FAC','CDR','DFB','CIT','NLP','SFA','GRP','DKP','RUP','UKRP'},
}
PERF=[f'club_{g}_{s}_365d' for g in GROUPS for s in ('appearances','minutes','goals','assists')]
TITLE=[f'{g}_winning_campaigns_{w}' for g in ('epl','ucl') for w in ('recorded','365d')]
PL_SOURCE='https://www.premierleague.com/en/news/58905/premier-league-explained'
UEFA_SOURCE='https://www.uefa.com/uefachampionsleague/news/0275-15407684c988-5b733e851bf5-1000--champions-league-winning-coaches-carlo-ancelotti-leads-the-way-luis-enrique-fifth-to-scoop-three-titles/'
# Season START year. Official winning club lists; only observed 2012/13–2023/24.
PL_WINNERS=['Manchester United','Manchester City','Chelsea','Leicester City','Chelsea','Manchester City','Manchester City','Liverpool','Manchester City','Manchester City','Manchester City','Manchester City']
CL_WINNERS=['Bayern Munich','Real Madrid','Barcelona','Real Madrid','Real Madrid','Real Madrid','Liverpool','Bayern Munich','Chelsea','Real Madrid','Manchester City','Real Madrid']


def norm(s):
    s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().casefold()
    s=re.sub(r'[^a-z0-9]+',' ',s).strip()
    s=re.sub(r'^(fc|cf) | (fc|cf)$','',s)
    aliases={'bayern munchen':'bayern munich','bayern muenchen':'bayern munich', 'man city':'manchester city','man utd':'manchester united','leicester':'leicester city'}
    return aliases.get(s,s)


def read_history(root, ids):
    raw=root/'data'/'raw'
    cols=['game_id','competition_id','season','date','home_club_id','away_club_id','home_club_name','away_club_name','round']
    g=pd.read_csv(raw/'games.csv',usecols=cols,dtype='string')
    g['date']=dates(g.date)
    if g.date.isna().any(): raise ValueError('Invalid game date; inspect audit')
    g=g[g.date.lt(CUTOFF)].drop_duplicates().copy()
    if g.game_id.isna().any() or g.game_id.duplicated().any(): raise ValueError('Conflicting/missing game ID')
    g['season']=pd.to_numeric(g.season,errors='coerce')
    scope={'GB1'}|set().union(*GROUPS.values())
    g=g[g.competition_id.isin(scope)].copy()
    cols=['player_id','game_id','date','competition_id','player_club_id','minutes_played','goals','assists']
    pieces=[]
    for a in pd.read_csv(raw/'appearances.csv',usecols=cols,dtype='string',chunksize=CHUNK):
        a=a[a.player_id.isin(ids)&a.competition_id.isin(scope)].copy()
        a['date']=dates(a.date)
        a=a[a.date.lt(CUTOFF)].copy()
        for c in ('minutes_played','goals','assists'):
            a[c]=pd.to_numeric(a[c],errors='coerce').astype(float)
        pieces.append(a)
    a=pd.concat(pieces,ignore_index=True).drop_duplicates()
    if a.game_id.isna().any() or a.duplicated(['player_id','game_id']).any(): raise ValueError('Conflicting/missing appearance keys')
    a=a[a.minutes_played.gt(0)&np.isfinite(a.minutes_played)].copy()
    z=a.merge(g[['game_id','date','competition_id','season','home_club_id','away_club_id']],on='game_id',how='left',suffixes=('','_game'),validate='many_to_one')
    good=(z.date.eq(z.date_game)&z.competition_id.eq(z.competition_id_game)&(z.player_club_id.eq(z.home_club_id)|z.player_club_id.eq(z.away_club_id))).fillna(False)
    if not good.all(): raise ValueError(f'{(~good).sum()} unaligned club appearance rows; inspect audit')
    z=z[a.columns.tolist()+['season']].copy()
    print(f'Verified selected club appearances: {len(z):,}',flush=True)
    return g,z


def title_reference(games):
    """Only known winning clubs, verified locally against completed seasons/finals.
    A date is conservative: final league matchday or UCL final, never before.
    Fail closed if expected edition cannot be aligned.
    """
    rows=[]
    for comp,winners,source in [('GB1',PL_WINNERS,PL_SOURCE),('CL',CL_WINNERS,UEFA_SOURCE)]:
        for season,winner in enumerate(winners,2012):
            g=games[games.competition_id.eq(comp)&games.season.eq(season)].copy()
            status='ok'; winner_id=None; completion=pd.NaT
            if comp=='GB1':
                candidates=g
                clubs=pd.concat([g.home_club_id,g.away_club_id],ignore_index=True).value_counts()
                if len(g)!=380 or len(clubs)!=20 or not clubs.eq(38).all(): status='incomplete_league_schedule'
            else:
                candidates=g[g['round'].astype('string').str.strip().str.casefold().isin(['final','finals','finale'])]
                if len(candidates)!=1: status='missing_or_multiple_final'
            sides=pd.concat([candidates[['home_club_id','home_club_name']].rename(columns={'home_club_id':'id','home_club_name':'name'}),candidates[['away_club_id','away_club_name']].rename(columns={'away_club_id':'id','away_club_name':'name'})])
            matched=sides.loc[sides.name.map(norm).eq(norm(winner)),'id'].dropna().unique()
            if len(matched)!=1: status='winner_not_uniquely_aligned'
            else: winner_id=str(matched[0])
            if len(candidates): completion=candidates.date.max()
            if comp=='CL' and status=='ok' and completion!=g.date.max(): status='final_not_last_fixture'
            if pd.isna(completion) or not pd.Timestamp(season+1,4,1)<=completion<=pd.Timestamp(season+1,9,1): status='unexpected_completion_date'
            rows.append(dict(competition_id=comp,season=season,winner_name=winner,winner_club_id=winner_id,completion_date=completion,source=source,status=status,fixture_rows=len(g)))
    return pd.DataFrame(rows)


def campaigns(apps, ref):
    ok=ref[ref.status.eq('ok')]
    c=apps.merge(ok,on=['competition_id','season'],how='inner',validate='many_to_one')
    c=c[c.player_club_id.eq(c.winner_club_id)&c.date.le(c.completion_date)].copy()
    return c.groupby(['player_id','competition_id','season','winner_club_id','completion_date'],as_index=False).agg(recorded_appearances=('game_id','size'),recorded_minutes=('minutes_played','sum'))


def add_club_features(df,apps,participation):
    groups={k:v for k,v in apps.groupby('player_id')}
    titles={k:v for k,v in participation.groupby('player_id')}
    empty=apps.iloc[:0]; empty_t=participation.iloc[:0]
    rows=[]
    for r in df[KEYS].itertuples(index=False):
        cutoff=r.valuation_date; start=cutoff-pd.Timedelta(days=365)
        g=groups.get(r.player_id,empty)
        w=g[g.date.ge(start)&g.date.lt(cutoff)]
        row={}
        for label,ids in GROUPS.items():
            v=w[w.competition_id.isin(ids)]
            vals={'appearances':len(v),'minutes':float(v.minutes_played.sum())}
            for s in ('goals','assists'):
                x=v[s].astype(float)
                vals[s]=float(x.sum()) if np.isfinite(x).all() and x.ge(0).all() else np.nan
            row.update({f'club_{label}_{s}_365d':value for s,value in vals.items()})
        t=titles.get(r.player_id,empty_t)
        for label,code in [('epl','GB1'),('ucl','CL')]:
            v=t[t.competition_id.eq(code)&t.completion_date.lt(cutoff)]
            row[f'{label}_winning_campaigns_recorded']=len(v)
            row[f'{label}_winning_campaigns_365d']=int(v.completion_date.ge(start).sum())
        rows.append(row)
    return pd.concat([df,pd.DataFrame(rows,index=df.index,columns=PERF+TITLE)],axis=1)


def load_recent(df,root):
    p=root/'results'/'market_value_v2'/'recent_form'/'recent_form_features.csv'
    r=pd.read_csv(p,usecols=KEYS+RECENT,dtype={'player_id':'string'})
    r['valuation_date']=dates(r.valuation_date)
    if r.duplicated(KEYS).any(): raise ValueError('Duplicate recent-form keys')
    z=df.merge(r,on=KEYS,how='left',validate='one_to_one',indicator=True)
    if not z._merge.eq('both').all(): raise ValueError('Missing V2C feature rows; rerun market_value_v2c.py')
    return z.drop(columns='_merge')


def run(df,out=OUT):
    if not df.split.isin(['train','validation']).all() or df.season_start.max()>2023 or df.valuation_date.ge(CUTOFF).any(): raise ValueError('Test rows forbidden')
    out.mkdir(parents=True,exist_ok=True)
    pred=[]; audit=[]
    for season in FOLDS:
        tr=df[df.season_start.lt(season)&df.prior_value_m.notna()&df.advanced_available]
        va=df[df.season_start.eq(season)&df.prior_value_m.notna()&df.advanced_available]
        if min(len(tr),len(va))<2 or tr.valuation_date.max()>=va.valuation_date.min(): raise ValueError('Invalid chronological fold')
        print(f'\n=== {season}/{str(season+1)[-2:]}: {len(tr)} train, {len(va)} validation ===',flush=True)
        audit.append(dict(season_start=season,train_rows=len(tr),validation_rows=len(va),with_recorded_ucl_365d=int(va.club_ucl_appearances_365d.gt(0).sum()),with_recorded_epl_title=int(va.epl_winning_campaigns_recorded.gt(0).sum()),with_recorded_ucl_title=int(va.ucl_winning_campaigns_recorded.gt(0).sum())))
        for name,extra in [('PriorValue',None),('V2C_90d',[]),('V2F_ClubPerformance',PERF),('V2F_TitleCampaigns',TITLE),('V2F_Both',PERF+TITLE)]:
            p=va.prior_value_m.to_numpy() if extra is None else form_prediction(tr,va,True,RECENT+extra)
            z=va[['player_id','name','position','valuation_date','season_start','prior_value_m']].copy()
            z['actual_eur_m']=va[TARGET]/1e6; z['predicted_eur_m']=p; z['model']=name
            pred.append(z)
            print(f'{name:24} MAE={metrics(z)["mae_eur_m"]:.4f}M',flush=True)
    preds=pd.concat(pred,ignore_index=True)
    preds['prior_value_band']=pd.cut(preds.prior_value_m,bins=[0,10,25,50,100,np.inf],labels=['<10M','10-<25M','25-<50M','50-<100M','100M+'],right=False)
    agg=summarize(preds,['model']).sort_values('mae_eur_m')
    for label,name in [('prior','PriorValue'),('v2c','V2C_90d')]:
        baseline=float(agg.loc[agg.model.eq(name),'mae_eur_m'].iloc[0]); delta=baseline-agg.mae_eur_m
        agg[f'mae_reduction_vs_{label}_eur_m']=delta
        agg[f'relative_reduction_vs_{label}_pct']=100*delta/baseline if baseline else np.nan
    df[KEYS+PERF+TITLE].to_csv(out/'club_achievement_features.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'fold_coverage.csv',index=False)
    preds.to_csv(out/'development_predictions.csv',index=False)
    agg.to_csv(out/'development_comparison.csv',index=False)
    for key in ('season_start','position','prior_value_band'):
        summarize(preds,['model',key]).to_csv(out/f'{key}_comparison.csv',index=False)
    (out/'protocol.json').write_text(json.dumps({'folds':list(FOLDS),'club_performance_features':PERF,'title_features':TITLE,'competitions':{k:sorted(v) for k,v in GROUPS.items()},'title_scope':'EPL and UCL 2012/13–2023/24; at least one recorded positive-minute appearance on winning club in edition; not individual medals','cutoffs':'strictly before valuation; titles available after final league matchday or UCL final','missing':'zero recorded appearances not proof of no participation outside archive; unknown events retained','international_features':False,'test_used':False,'deployment_model_saved':False,'sources':[PL_SOURCE,UEFA_SOURCE]},indent=2),encoding='utf-8')
    print('\n=== FEATURE COVERAGE ===\n'+pd.DataFrame(audit).to_string(index=False))
    print('\n=== POOLED DEVELOPMENT RESULTS ===\n'+agg.round(4).to_string(index=False))
    elite=preds[preds.prior_value_m.ge(100)]
    print('\n=== PRIOR VALUE >= EUR 100M ===\n'+(summarize(elite,['model']).round(4).to_string(index=False) if len(elite) else 'No rows'))
    print('\nSaved:',out,'\nV1 and earlier V2 experiments unchanged. No fresh holdout or deployment model.')
    return agg


def main(root=ROOT):
    out=root/'results'/'market_value_v2'/'club_achievements'; out.mkdir(parents=True,exist_ok=True)
    df=load_recent(add_history(load_data()),root)
    games,apps=read_history(root,set(df.player_id))
    ref=title_reference(games)
    ref.to_csv(out/'title_reference_audit.csv',index=False)
    print('\n=== TITLE REFERENCE AUDIT ===\n'+ref[['competition_id','season','winner_name','completion_date','status']].to_string(index=False))
    if not ref.status.eq('ok').all(): raise ValueError('Some official winning editions did not align. Review title_reference_audit.csv; no model training performed.')
    p=campaigns(apps,ref); p.to_csv(out/'recorded_title_campaigns.csv',index=False)
    print(f'Player-title campaign participation rows: {len(p):,}')
    run(add_club_features(df,apps,p),out)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
