"""Phase 3E: import historical Opta and Understat snapshots, never train a model.
Save in database/. Default is local dry run; --import writes two new tables only.
Requires the existing Phase 3C importer and original src files.
"""
import argparse
import getpass
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text, URL
from populate_transferiq import require, integer, dates, records
ROOT = Path(__file__).resolve().parents[1]
KEY = ['player_id','valuation_date']
OPTA = ['identity_mapped', 'opta_expected_matches_365d', 'opta_matched_matches_365d', 'opta_usable_matches_365d', 'opta_match_coverage', 'opta_minute_coverage', 'opta_minutes_ratio', 'advanced_available', 'opta_minutes_365d', 'opta_gk_minutes_365d', 'opta_passes_365d', 'obs_passes_fraction', 'opta_successful_passes_365d', 'obs_successful_passes_fraction', 'opta_long_balls_365d', 'obs_long_balls_fraction', 'opta_successful_long_balls_365d', 'obs_successful_long_balls_fraction', 'opta_duels_won_365d', 'obs_duels_won_fraction', 'opta_duels_lost_365d', 'obs_duels_lost_fraction', 'opta_aerial_won_365d', 'obs_aerial_won_fraction', 'opta_aerial_lost_365d', 'obs_aerial_lost_fraction', 'opta_tackles_365d', 'obs_tackles_fraction', 'opta_tackles_won_365d', 'obs_tackles_won_fraction', 'opta_interceptions_365d', 'obs_interceptions_fraction', 'opta_clearances_365d', 'obs_clearances_fraction', 'opta_blocks_365d', 'obs_blocks_fraction', 'opta_recoveries_365d', 'obs_recoveries_fraction', 'opta_shots_365d', 'obs_shots_fraction', 'opta_shots_on_target_365d', 'obs_shots_on_target_fraction', 'opta_big_chances_created_365d', 'obs_big_chances_created_fraction', 'opta_big_chances_missed_365d', 'obs_big_chances_missed_fraction', 'opta_shot_assists_365d', 'obs_shot_assists_fraction', 'opta_dribbles_won_365d', 'obs_dribbles_won_fraction', 'opta_dribble_attempts_365d', 'obs_dribble_attempts_fraction', 'opta_touches_365d', 'obs_touches_fraction', 'opta_errors_leading_to_goal_365d', 'obs_errors_leading_to_goal_fraction', 'opta_passes_per90', 'opta_successful_passes_per90', 'opta_duels_won_per90', 'opta_aerial_won_per90', 'opta_tackles_per90', 'opta_interceptions_per90', 'opta_clearances_per90', 'opta_blocks_per90', 'opta_recoveries_per90', 'opta_shots_per90', 'opta_shots_on_target_per90', 'opta_big_chances_created_per90', 'opta_shot_assists_per90', 'opta_dribbles_won_per90', 'opta_touches_per90', 'opta_pass_accuracy_pct', 'opta_long_ball_accuracy_pct', 'opta_tackle_success_pct', 'opta_shot_accuracy_pct', 'opta_dribble_success_pct', 'opta_duel_success_pct', 'opta_aerial_success_pct', 'opta_gk_saves_365d', 'obs_gk_saves_fraction', 'opta_gk_saves_per90', 'opta_gk_clean_sheets_365d', 'obs_gk_clean_sheets_fraction', 'opta_gk_clean_sheets_per90', 'opta_gk_goals_conceded_365d', 'obs_gk_goals_conceded_fraction', 'opta_gk_goals_conceded_per90']
US = ['us_identity_mapped', 'us_expected_matches_90d', 'us_matched_matches_90d', 'us_match_coverage_90d', 'us_minute_coverage_90d', 'us_window_usable_90d', 'us_xg_90d', 'us_xg_per90_90d', 'us_goals_minus_xg_90d', 'us_xa_90d', 'us_xa_per90_90d', 'us_assists_minus_xa_90d', 'us_expected_matches_365d', 'us_matched_matches_365d', 'us_match_coverage_365d', 'us_minute_coverage_365d', 'us_window_usable_365d', 'us_xg_365d', 'us_xg_per90_365d', 'us_goals_minus_xg_365d', 'us_xa_365d', 'us_xa_per90_365d', 'us_assists_minus_xa_365d', 'us_available']
FLAGS = ['identity_mapped', 'advanced_available', 'us_identity_mapped', 'us_available', 'us_window_usable_90d', 'us_window_usable_365d']
COUNTS = ['opta_expected_matches_365d', 'opta_matched_matches_365d', 'opta_usable_matches_365d', 'us_expected_matches_90d', 'us_matched_matches_90d', 'us_expected_matches_365d', 'us_matched_matches_365d']
FRACTIONS = ['opta_match_coverage', 'opta_minute_coverage', 'obs_passes_fraction', 'obs_successful_passes_fraction', 'obs_long_balls_fraction', 'obs_successful_long_balls_fraction', 'obs_duels_won_fraction', 'obs_duels_lost_fraction', 'obs_aerial_won_fraction', 'obs_aerial_lost_fraction', 'obs_tackles_fraction', 'obs_tackles_won_fraction', 'obs_interceptions_fraction', 'obs_clearances_fraction', 'obs_blocks_fraction', 'obs_recoveries_fraction', 'obs_shots_fraction', 'obs_shots_on_target_fraction', 'obs_big_chances_created_fraction', 'obs_big_chances_missed_fraction', 'obs_shot_assists_fraction', 'obs_dribbles_won_fraction', 'obs_dribble_attempts_fraction', 'obs_touches_fraction', 'obs_errors_leading_to_goal_fraction', 'obs_gk_saves_fraction', 'obs_gk_clean_sheets_fraction', 'obs_gk_goals_conceded_fraction', 'us_match_coverage_90d', 'us_minute_coverage_90d', 'us_match_coverage_365d', 'us_minute_coverage_365d']
TABLES = {'opta_performance_365d': OPTA, 'understat_performance': US}


def clean(frame, cols):
    f=frame[KEY+cols].copy()
    f['player_id']=integer(f.player_id,'player_id',1)
    f['valuation_date']=dates(f.valuation_date,'valuation_date')
    require(not f.duplicated(KEY).any(),'Duplicate snapshot keys')
    for c in cols:
        if c in FLAGS:
            s=f[c].astype(str).str.strip().str.lower()
            require(s.isin(['true','false','0','1']).all(),f'Invalid flag {c}')
            f[c]=s.isin(['true','1']).astype(int)
        elif c in COUNTS:
            f[c]=integer(f[c],c)
        else:
            v=pd.to_numeric(f[c],errors='raise').astype(float)
            require(np.isfinite(v.dropna()).all(),f'Nonfinite {c}')
            if c in FRACTIONS: require(v.dropna().between(0,1).all(),f'Invalid coverage {c}')
            elif not ('minus_xg' in c or 'minus_xa' in c): require(v.dropna().ge(0).all(),f'Negative {c}')
            f[c]=v
    return f


def check_equal(expected, actual, label):
    a={tuple(r[k] for k in KEY):r for r in expected}; b={tuple(r[k] for k in KEY):r for r in actual}
    require(len(a)==len(expected) and len(b)==len(actual) and a.keys()==b.keys(),f'{label}: key mismatch')
    for key,r in a.items():
        for c,x in r.items():
            y=b[key][c]
            if x is None: ok=y is None
            elif isinstance(x,float): ok=y is not None and math.isclose(x,float(y),rel_tol=1e-10,abs_tol=1e-8)
            else: ok=x==y
            require(ok,f'{label}: mismatch {key}, {c}')


def prepare():
    sys.path.insert(0,str(ROOT/'src'))
    from advanced_data_preprocessing import read_tm
    from market_value_v2de import expected_features, EVENTS
    source=pd.read_csv(ROOT/'data/processed/pl_market_value_enriched.csv',usecols=KEY+['split']+OPTA,dtype={'player_id':'string'})
    opta=clean(source,OPTA)
    require(len(opta)==11126 and opta.advanced_available.sum()==10143,'Unexpected Opta snapshot counts')
    require(opta.opta_usable_matches_365d.le(opta.opta_matched_matches_365d).all() and opta.opta_matched_matches_365d.le(opta.opta_expected_matches_365d).all(),'Invalid Opta match counts')
    good=opta.advanced_available.eq(1)
    require((opta.loc[good,'identity_mapped'].eq(1) & opta.loc[good,'opta_match_coverage'].ge(.9) & opta.loc[good,'opta_minute_coverage'].ge(.9)).all(),'Invalid Opta availability')
    base=source[KEY].copy()
    base['valuation_date']=pd.to_datetime(base.valuation_date,utc=True,errors='raise').dt.tz_localize(None).dt.normalize()
    base['player_id']=base.player_id.astype(str)
    print('Reading recorded EPL appearances in batches...',flush=True)
    tm=read_tm(set(base.player_id))
    u=pd.read_csv(ROOT/'data/processed/understat_aligned_matches.csv',usecols=['player_id','date','minutes_played',*EVENTS],dtype={'player_id':'string'})
    mapping=pd.read_csv(ROOT/'data/processed/understat_player_mapping.csv',usecols=['transfermarkt_id','understat_id','status'],dtype='string')
    require(mapping.status.eq('accepted').all() and not mapping[['transfermarkt_id','understat_id']].isna().any().any() and not mapping.transfermarkt_id.duplicated().any() and not mapping.understat_id.duplicated().any(),'Invalid accepted Understat mapping')
    # Same usable-appearance rule as V2DE; all source dates remain strictly prior to each target date.
    t=tm[['player_id','date','minutes_played']].copy()
    u=u.rename(columns={'minutes_played':'aligned_tm_minutes'})
    for f in (t,u):
        f['player_id']=f.player_id.astype(str)
        f['date']=pd.to_datetime(f.date,utc=True,errors='raise').dt.tz_localize(None).dt.normalize()
        require(not f[ ['player_id','date'] ].isna().any().any() and not f.duplicated(['player_id','date']).any(),'Invalid appearance keys')
    for c in ['aligned_tm_minutes',*EVENTS]: u[c]=pd.to_numeric(u[c],errors='raise')
    t['minutes_played']=pd.to_numeric(t.minutes_played,errors='raise')
    require(np.isfinite(t.minutes_played).all() and t.minutes_played.gt(0).all(),'Invalid recorded minutes')
    j=t.merge(u,on=['player_id','date'],how='left',validate='one_to_one',indicator=True)
    j['usable']=j['_merge'].eq('both') & j.minutes_played.eq(j.aligned_tm_minutes) & np.isfinite(j[EVENTS]).all(axis=1) & j[EVENTS].ge(0).all(axis=1) & j.time.gt(0)
    print('Rebuilding Understat windows for all historical snapshots (no model fitting)...',flush=True)
    under=clean(expected_features(base,j,set(mapping.transfermarkt_id.astype(str))),US)
    # Compare the existing development feature archive to the freshly rebuilt subset.
    dev=clean(pd.read_csv(ROOT/'results/market_value_v2/expected_performance/understat_rolling_features.csv'),US)
    dk=opta.loc[source.split.ne('test').to_numpy(),KEY]
    require(len(dev)==len(dk)==8467,'Unexpected development snapshot count')
    check_equal(records(dev),records(under.merge(dk,on=KEY,validate='one_to_one')),'Understat development parity')
    require(len(under)==len(opta),'Understat snapshot count mismatch')
    for label,f,flag in [('Opta',opta,'advanced_available'),('Understat',under,'us_available')]:
        summary=f.merge(opta[KEY].assign(split=source.split.to_numpy()),on=KEY,validate='one_to_one').groupby('split')[flag].agg(['size','sum','mean'])
        print(f'\n{label} availability by split:\n{summary.to_string()}')
    print('Understat development feature parity passed.')
    return {'opta_performance_365d':opta,'understat_performance':under}


def migrate(engine, tables):
    with engine.connect() as conn:
        require(conn.execute(text("SELECT GET_LOCK('transferiq_phase3e_import',10)")).scalar_one()==1,'Could not acquire import lock')
        try:
            # Check the new tables are transactional before writing anything.
            engines=dict(conn.execute(text("SELECT TABLE_NAME, ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME IN ('opta_performance_365d','understat_performance')")).all())
            require(engines=={t:'InnoDB' for t in tables},'New InnoDB tables missing; execute schema first')
            dbkeys=set(conn.execute(text('SELECT player_id, valuation_date FROM valuation_snapshots')).all())
            for t,f in tables.items(): require(dbkeys==set(map(tuple,f[KEY].to_numpy())),f'{t}: core snapshot keys differ')
            flags=dict(((r[0],r[1]),r[2]) for r in conn.execute(text('SELECT player_id, valuation_date, advanced_available FROM retrospective_predictions')))
            require(all(flags.get((r.player_id,r.valuation_date),r.advanced_available)==r.advanced_available for r in tables['opta_performance_365d'].itertuples()),'Opta flags differ from frozen predictions')
            sizes={t:conn.execute(text(f'SELECT COUNT(*) FROM `{t}`')).scalar_one() for t in tables}
            empty=all(n==0 for n in sizes.values())
            require(empty or all(sizes[t]==len(f) for t,f in tables.items()),'Partial or different import; no overwrite')
            for t,f in tables.items():
                cols=KEY+TABLES[t]; fields=','.join(f'`{c}`' for c in cols); data=records(f[cols])
                if empty:
                    stmt=text(f'INSERT INTO `{t}` ({fields}) VALUES ('+','.join(':'+c for c in cols)+')')
                    for i in range(0,len(data),500): conn.execute(stmt,data[i:i+500])
                got=[dict(r) for r in conn.execute(text(f'SELECT {fields} FROM `{t}`')).mappings()]
                check_equal(data,got,t)
                print(f'{t}: {len(got):,} verified')
            conn.commit()
        except Exception:
            conn.rollback(); raise
        finally:
            conn.execute(text("SELECT RELEASE_LOCK('transferiq_phase3e_import')"))
            conn.rollback()
    return empty


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--import',dest='do_import',action='store_true')
    args=parser.parse_args()
    tables=prepare()
    print('Local source validation passed.')
    if not args.do_import:
        print('Dry run only; no database writes.'); return
    password=getpass.getpass('MySQL password for transferiq_loader (not displayed): ')
    require(bool(password),'Password required')
    engine=create_engine(URL.create('mysql+pymysql',username='transferiq_loader',password=password,host='127.0.0.1',port=3306,database='transferiq',query={'charset':'utf8mb4'}),pool_pre_ping=True,hide_parameters=True)
    try: inserted=migrate(engine,tables)
    finally: engine.dispose()
    print('Import committed successfully.' if inserted else 'Existing data matches; no changes made.')
    print('Existing five tables, source files and models unchanged.')

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'Import stopped: {type(exc).__name__}: {getattr(exc,"orig",exc)}',file=sys.stderr)
        sys.exit(1)
