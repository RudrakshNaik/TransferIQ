"""TransferIQ Phase 7: enrich historical valuations with Opta match statistics.
Run from project root: python src/advanced_data_preprocessing.py
Original CSVs are read-only. Requires audit_opta_quality.py.
Null event counts are provisionally interpreted as zero on confirmed matched
appearances only; diagnostics and coverage are retained. No future match data
is used for rolling features. Identity mapping is retrospective.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from audit_opta_quality import select_batches, parse_dates, SEASONS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
OPTA = ROOT / 'data' / 'supplementary' / 'opta'
RESULTS = ROOT / 'results' / 'advanced'
START = pd.Timestamp('2016-07-01', tz='UTC')
END = pd.Timestamp('2026-07-01', tz='UTC')
MIN_COVERAGE = 0.90  # Prespecified initial threshold, not tuned on test data.
COUNTS = {
    'totalPass':'passes', 'accuratePass':'successful_passes',
    'totalLongBalls':'long_balls', 'accurateLongBalls':'successful_long_balls',
    'duelWon':'duels_won', 'duelLost':'duels_lost',
    'aerialWon':'aerial_won', 'aerialLost':'aerial_lost',
    'totalTackle':'tackles', 'wonTackle':'tackles_won',
    'interception':'interceptions', 'totalClearance':'clearances',
    'outfielderBlock':'blocks', 'ballRecovery':'recoveries',
    'totalScoringAtt':'shots', 'ontargetScoringAtt':'shots_on_target',
    'bigChanceCreated':'big_chances_created', 'bigChanceMissed':'big_chances_missed',
    'totalAttAssist':'shot_assists', 'wonContest':'dribbles_won',
    'totalContest':'dribble_attempts', 'touches':'touches',
    'errorLeadToGoal':'errors_leading_to_goal',
}
GK = {'saves':'saves', 'cleanSheet':'clean_sheets', 'goalsConceded':'goals_conceded'}
PER90 = ['passes','successful_passes','duels_won','aerial_won','tackles',
         'interceptions','clearances','blocks','recoveries','shots','shots_on_target',
         'big_chances_created','shot_assists','dribbles_won','touches']
RATIOS = {
    'pass_accuracy_pct': ('successful_passes','passes'),
    'long_ball_accuracy_pct': ('successful_long_balls','long_balls'),
    'tackle_success_pct': ('tackles_won','tackles'),
    'shot_accuracy_pct': ('shots_on_target','shots'),
    'dribble_success_pct': ('dribbles_won','dribble_attempts'),
}

def read_tm(ids):
    parts=[]
    cols=['player_id','game_id','date','competition_id','minutes_played','goals','assists']
    for c in pd.read_csv(RAW/'appearances.csv',usecols=cols,dtype={'player_id':'string'},chunksize=50000):
        c=c[c.competition_id.eq('GB1') & c.player_id.isin(ids)].copy()
        c['date']=parse_dates(c.date)
        for k in ('minutes_played','goals','assists'):
            c[k]=pd.to_numeric(c[k],errors='coerce')
        c=c[c.date.ge(START)&c.date.lt(END)&c.minutes_played.gt(0)]
        if len(c): parts.append(c)
    if not parts: raise ValueError('No Transfermarkt appearances found.')
    tm=pd.concat(parts,ignore_index=True).drop_duplicates(['player_id','game_id'])
    # A player should have at most one EPL match per calendar day.
    if tm.duplicated(['player_id','date']).any():
        raise ValueError('Multiple Transfermarkt matches on the same player-date; audit before merging.')
    return tm[['player_id','date','minutes_played','goals','assists']]

def read_opta(mapping):
    cols=['competition','season','match_id','match_date','player_id','position','minsPlayed','goals','goalAssist',*COUNTS,*GK]
    parts=[]
    ids=mapping.opta_id.tolist()
    for c in select_batches(OPTA/'opta_player_stats.parquet',cols,{'competition':['EPL'],'season':SEASONS,'player_id':ids}):
        c=c.rename(columns={'player_id':'opta_id','goals':'opta_goals','goalAssist':'opta_assists'})
        c['opta_id']=c.opta_id.astype('string')
        c['date']=parse_dates(c.match_date)
        if c.date.isna().any(): raise ValueError('Invalid Opta match dates; rerun the audit.')
        for k in ['minsPlayed','opta_goals','opta_assists',*COUNTS,*GK]:
            c[k]=pd.to_numeric(c[k],errors='coerce')
        c=c[c.minsPlayed.gt(0)&c.date.ge(START)&c.date.lt(END)].copy()
        if len(c): parts.append(c)
    if not parts: raise ValueError('No Opta appearances for mapped players.')
    op=pd.concat(parts,ignore_index=True)
    if op.duplicated(['opta_id','date']).any():
        raise ValueError('Multiple Opta matches on the same player-date; audit before merging.')
    return op.merge(mapping,left_on='opta_id',right_on='opta_id',validate='many_to_one').drop(columns=['opta_id'])

def percent(num,den):
    return 100*num/den if np.isfinite(num) and np.isfinite(den) and 0<=num<=den and den>0 else np.nan

def per90(num,minutes):
    return num*90/minutes if np.isfinite(num) and minutes>0 else np.nan

def prepare_matches(tm,op):
    joined=tm.merge(op,on=['player_id','date'],how='left',validate='one_to_one',indicator=True)
    joined['matched']=joined['_merge'].eq('both')
    # A positive-minute row with some core event information is considered usable.
    # This is a provisional sparse-feed rule, not proof of complete event coverage.
    joined['usable']=joined['matched'] & joined[['touches','totalPass','duelWon','duelLost']].notna().any(axis=1)
    joined['usable_minutes']=joined.minsPlayed.where(joined.usable,0).fillna(0)
    joined['expected_usable_minutes']=joined.minutes_played.where(joined.usable,0)
    return joined

def enrich(base,joined,mapped_ids):
    groups={pid:g.sort_values('date') for pid,g in joined.groupby('player_id')}
    output=[]
    for r in base.itertuples(index=False):
        day=r.valuation_date
        row={'identity_mapped': r.player_id in mapped_ids,
             'opta_expected_matches_365d':0,'opta_matched_matches_365d':0,
             'opta_usable_matches_365d':0,'opta_match_coverage':np.nan,
             'opta_minute_coverage':np.nan,'opta_minutes_ratio':np.nan,
             'advanced_available':False}
        g=groups.get(r.player_id)
        if g is not None:
            w=g[(g.date>=day-pd.Timedelta(days=365))&(g.date<day)]
            u=w[w.usable]
            expected=len(w)
            row.update(opta_expected_matches_365d=expected,
                       opta_matched_matches_365d=int(w.matched.sum()),
                       opta_usable_matches_365d=len(u))
            if expected:
                row['opta_match_coverage']=len(u)/expected
                row['opta_minute_coverage']=u.minutes_played.sum()/w.minutes_played.sum()
            minutes=u.minsPlayed.sum()
            if len(u): row['opta_minutes_ratio']=minutes/u.minutes_played.sum()
            if (row['identity_mapped'] and len(u) and minutes>0
                and row['opta_match_coverage']>=MIN_COVERAGE
                and row['opta_minute_coverage']>=MIN_COVERAGE):
                row['advanced_available']=True
                row['opta_minutes_365d']=minutes
                # Count null events as zero ONLY on usable matched appearances.
                # Retain observed fractions to make this assumption auditable.
                sums={}
                for col,label in COUNTS.items():
                    valid=u[col].where(u[col].ge(0))
                    # Negative recorded counts are invalid, not zero events.
                    sums[label]=np.nan if u[col].lt(0).any() else float(valid.fillna(0).sum())
                    row[f'opta_{label}_365d']=sums[label]
                    row[f'obs_{label}_fraction']=valid.notna().mean()
                for label in PER90:
                    row[f'opta_{label}_per90']=per90(sums[label],minutes)
                for label,(num,den) in RATIOS.items():
                    row[f'opta_{label}']=percent(sums[num],sums[den])
                row['opta_duel_success_pct']=percent(sums['duels_won'],sums['duels_won']+sums['duels_lost'])
                row['opta_aerial_success_pct']=percent(sums['aerial_won'],sums['aerial_won']+sums['aerial_lost'])
                # Only explicit goalkeeper appearances count for these statistics.
                # Goalkeeper substitutes without a specific position may be omitted.
                k=u[u.position.eq('Goalkeeper')]
                if len(k):
                    km=k.minsPlayed.sum()
                    row['opta_gk_minutes_365d']=km
                    for col,label in GK.items():
                        n=np.nan if k[col].lt(0).any() else float(k[col].fillna(0).sum())
                        row[f'opta_gk_{label}_365d']=n
                        row[f'obs_gk_{label}_fraction']=k[col].ge(0).mean()
                        row[f'opta_gk_{label}_per90']=per90(n,km)
        output.append(row)
    # Stable feature schema even if no windows qualify or no GK rows occur.
    extra=pd.DataFrame(output,index=base.index)
    wanted=['opta_minutes_365d','opta_gk_minutes_365d']
    for label in COUNTS.values(): wanted += [f'opta_{label}_365d',f'obs_{label}_fraction']
    wanted += [f'opta_{label}_per90' for label in PER90]
    wanted += [f'opta_{label}' for label in [*RATIOS,'duel_success_pct','aerial_success_pct']]
    for label in GK.values(): wanted += [f'opta_gk_{label}_365d',f'obs_gk_{label}_fraction',f'opta_gk_{label}_per90']
    for col in wanted:
        if col not in extra: extra[col]=np.nan
    return pd.concat([base,extra],axis=1)

def diagnostics(joined):
    # Compare sparse null-as-zero convention with the independent provider on
    # training-era matches only. Agreement is evidence, not universal validation.
    j=joined[joined.usable & joined.date.lt(pd.Timestamp('2023-07-01',tz='UTC'))]
    records=[]
    for a,b in [('goals','opta_goals'),('assists','opta_assists')]:
        x=j[j[a].notna()]
        n=x[b].isna()
        records.append(dict(stat=a,matched_train_era_rows=len(x),null_opta_rows=int(n.sum()),
                            tm_zero_when_opta_null_pct=100*x.loc[n,a].eq(0).mean(),
                            agreement_after_null_to_zero_pct=100*x[a].eq(x[b].fillna(0)).mean()))
    return pd.DataFrame(records)

def main():
    base=pd.read_csv(PROCESSED/'pl_market_value.csv',dtype={'player_id':'string'})
    base['valuation_date']=parse_dates(base.valuation_date)
    if base.valuation_date.isna().any() or base.duplicated(['player_id','valuation_date']).any():
        raise ValueError('Invalid/duplicate base valuation keys.')
    mapping=pd.read_csv(PROCESSED/'player_id_mapping.csv',dtype={'transfermarkt_id':'string','opta_id':'string'})
    mapping=mapping.loc[mapping.status.eq('accepted'),['transfermarkt_id','opta_id']].rename(columns={'transfermarkt_id':'player_id'})
    if mapping.isna().any().any() or mapping.player_id.duplicated().any() or mapping.opta_id.duplicated().any():
        raise ValueError('Accepted mapping must be non-null and one-to-one.')
    ids=set(mapping.player_id)
    print('Reading Transfermarkt positive-minute appearances...',flush=True)
    tm=read_tm(set(base.player_id))
    print('Reading Opta in batches...',flush=True)
    op=read_opta(mapping)
    print('Joining on mapped player ID and exact match date...',flush=True)
    joined=prepare_matches(tm,op)
    print(f'Transfermarkt playing rows: {len(joined):,}; matched Opta: {joined.matched.sum():,}; usable: {joined.usable.sum():,}',flush=True)
    diag=diagnostics(joined)
    print('\n=== TRAINING-ERA SPARSE EVENT CHECK ===\n'+diag.round(2).to_string(index=False))
    print('\nCalculating strictly prior 365-day windows...',flush=True)
    out=enrich(base,joined,ids)
    assert len(out)==len(base)
    coverage=out.groupby('split').agg(valuation_rows=('player_id','size'),mapped_rows=('identity_mapped','sum'),advanced_rows=('advanced_available','sum'))
    coverage['advanced_fraction']=coverage.advanced_rows/coverage.valuation_rows
    print('\n=== WINDOW COVERAGE BY SPLIT ===\n'+coverage.round(4).to_string())
    print(f'\nOriginal rows retained: {len(out):,}; new columns: {len(out.columns)-len(base.columns)}; total columns: {len(out.columns)}')
    features=[c for c in out if c.startswith('opta_') and (c.endswith('_365d') or c.endswith('_per90') or c.endswith('_pct')) and c not in ['opta_expected_matches_365d','opta_matched_matches_365d','opta_usable_matches_365d']]
    ready=out[out.advanced_available & out.split.eq('train')]
    missing=ready[features].isna().mean().mul(100).rename('missing_pct_training_ready')
    print('\n=== TRAINING ADVANCED FEATURES: MISSING % ===\n'+missing.round(2).to_string())
    RESULTS.mkdir(parents=True,exist_ok=True)
    diag.to_csv(RESULTS/'sparse_event_check.csv',index=False)
    coverage.to_csv(RESULTS/'window_coverage_by_split.csv')
    missing.to_csv(RESULTS/'training_feature_missingness.csv')
    quality_cols=['player_id','valuation_date','split','identity_mapped','advanced_available','opta_expected_matches_365d','opta_matched_matches_365d','opta_usable_matches_365d','opta_match_coverage','opta_minute_coverage','opta_minutes_ratio']
    out[quality_cols].to_csv(RESULTS/'window_quality.csv',index=False)
    out['valuation_date']=out.valuation_date.dt.strftime('%Y-%m-%d')
    path=PROCESSED/'pl_market_value_enriched.csv'
    out.to_csv(path,index=False)
    print('\nSaved:',path)
    print('Reports:',RESULTS)
    print('Original dataset unchanged. Sparse-event assumption provisional; review diagnostics before training.')

if __name__=='__main__':
    main()
