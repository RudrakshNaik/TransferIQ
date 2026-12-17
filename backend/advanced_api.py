"""TransferIQ Phase 3E: read-only advanced statistics API.
Save as backend/advanced_api.py. Requires the fixed backend/mysql_api.py.
Run from project root: python -m backend.advanced_api
No database writes, model fitting, or live predictions.
"""
from contextlib import asynccontextmanager
from datetime import date
import getpass
import math

from fastapi import HTTPException, Request
from sqlalchemy import create_engine, text, URL
import uvicorn

from . import mysql_api as base

OPTA = ['identity_mapped',
 'opta_expected_matches_365d',
 'opta_matched_matches_365d',
 'opta_usable_matches_365d',
 'opta_match_coverage',
 'opta_minute_coverage',
 'opta_minutes_ratio',
 'advanced_available',
 'opta_minutes_365d',
 'opta_gk_minutes_365d',
 'opta_passes_365d',
 'obs_passes_fraction',
 'opta_successful_passes_365d',
 'obs_successful_passes_fraction',
 'opta_long_balls_365d',
 'obs_long_balls_fraction',
 'opta_successful_long_balls_365d',
 'obs_successful_long_balls_fraction',
 'opta_duels_won_365d',
 'obs_duels_won_fraction',
 'opta_duels_lost_365d',
 'obs_duels_lost_fraction',
 'opta_aerial_won_365d',
 'obs_aerial_won_fraction',
 'opta_aerial_lost_365d',
 'obs_aerial_lost_fraction',
 'opta_tackles_365d',
 'obs_tackles_fraction',
 'opta_tackles_won_365d',
 'obs_tackles_won_fraction',
 'opta_interceptions_365d',
 'obs_interceptions_fraction',
 'opta_clearances_365d',
 'obs_clearances_fraction',
 'opta_blocks_365d',
 'obs_blocks_fraction',
 'opta_recoveries_365d',
 'obs_recoveries_fraction',
 'opta_shots_365d',
 'obs_shots_fraction',
 'opta_shots_on_target_365d',
 'obs_shots_on_target_fraction',
 'opta_big_chances_created_365d',
 'obs_big_chances_created_fraction',
 'opta_big_chances_missed_365d',
 'obs_big_chances_missed_fraction',
 'opta_shot_assists_365d',
 'obs_shot_assists_fraction',
 'opta_dribbles_won_365d',
 'obs_dribbles_won_fraction',
 'opta_dribble_attempts_365d',
 'obs_dribble_attempts_fraction',
 'opta_touches_365d',
 'obs_touches_fraction',
 'opta_errors_leading_to_goal_365d',
 'obs_errors_leading_to_goal_fraction',
 'opta_passes_per90',
 'opta_successful_passes_per90',
 'opta_duels_won_per90',
 'opta_aerial_won_per90',
 'opta_tackles_per90',
 'opta_interceptions_per90',
 'opta_clearances_per90',
 'opta_blocks_per90',
 'opta_recoveries_per90',
 'opta_shots_per90',
 'opta_shots_on_target_per90',
 'opta_big_chances_created_per90',
 'opta_shot_assists_per90',
 'opta_dribbles_won_per90',
 'opta_touches_per90',
 'opta_pass_accuracy_pct',
 'opta_long_ball_accuracy_pct',
 'opta_tackle_success_pct',
 'opta_shot_accuracy_pct',
 'opta_dribble_success_pct',
 'opta_duel_success_pct',
 'opta_aerial_success_pct',
 'opta_gk_saves_365d',
 'obs_gk_saves_fraction',
 'opta_gk_saves_per90',
 'opta_gk_clean_sheets_365d',
 'obs_gk_clean_sheets_fraction',
 'opta_gk_clean_sheets_per90',
 'opta_gk_goals_conceded_365d',
 'obs_gk_goals_conceded_fraction',
 'opta_gk_goals_conceded_per90']
US = ['us_identity_mapped',
 'us_expected_matches_90d',
 'us_matched_matches_90d',
 'us_match_coverage_90d',
 'us_minute_coverage_90d',
 'us_window_usable_90d',
 'us_xg_90d',
 'us_xg_per90_90d',
 'us_goals_minus_xg_90d',
 'us_xa_90d',
 'us_xa_per90_90d',
 'us_assists_minus_xa_90d',
 'us_expected_matches_365d',
 'us_matched_matches_365d',
 'us_match_coverage_365d',
 'us_minute_coverage_365d',
 'us_window_usable_365d',
 'us_xg_365d',
 'us_xg_per90_365d',
 'us_goals_minus_xg_365d',
 'us_xa_365d',
 'us_xa_per90_365d',
 'us_assists_minus_xa_365d',
 'us_available']

EXPECTED = {
    'opta_performance_365d': (11126, 10143),
    'understat_performance': (11126, 9549),
}
OPTA_NOTE = ('Recorded EPL performance in the preceding 365 days; coverage thresholds apply. '
             'Sparse Opta event fields were provisionally interpreted as zero during preprocessing. '
             'Observation fractions are diagnostics, not proof of event completeness.')
US_NOTE = ('Understat recorded EPL expected metrics for preceding 90 and 365 days. '
           'Both nonempty windows must pass 90% appearance and minute coverage; annual coverage is required. '
           'An empty recent window has undefined metrics. Values are matched-match totals, not scaled estimates. '
           'Archive ends 2026-04-13; xG and xA are not inputs to the selected V2C model.')
SQL = ('SELECT v.player_id, p.name, c.club_name AS club, v.position, v.valuation_date, '
       + ', '.join('o.`'+k+'`' for k in OPTA) + ', '
       + ', '.join('u.`'+k+'`' for k in US) + '\nFROM valuation_snapshots v\nJOIN players p ON p.player_id=v.player_id\nJOIN clubs c ON c.club_id=v.club_id\nJOIN opta_performance_365d o ON o.player_id=v.player_id AND o.valuation_date=v.valuation_date\nJOIN understat_performance u ON u.player_id=v.player_id AND u.valuation_date=v.valuation_date\nWHERE v.player_id=:player_id AND v.valuation_date<=:cutoff\nORDER BY v.valuation_date DESC LIMIT 1')
COVERAGE_SQL = """SELECT v.dataset_split AS split, COUNT(*) AS records,
    SUM(CASE WHEN o.advanced_available=1 THEN 1 ELSE 0 END) AS opta_usable,
    SUM(CASE WHEN u.us_available=1 THEN 1 ELSE 0 END) AS understat_usable,
    SUM(CASE WHEN o.advanced_available=1 AND u.us_available=1 THEN 1 ELSE 0 END) AS both_usable
FROM valuation_snapshots v
LEFT JOIN opta_performance_365d o ON o.player_id=v.player_id AND o.valuation_date=v.valuation_date
LEFT JOIN understat_performance u ON u.player_id=v.player_id AND u.valuation_date=v.valuation_date
GROUP BY v.dataset_split"""


def verify_advanced(engine, expected=EXPECTED):
    # Verify counts, coverage, key alignment, and agreement with frozen routing flags.
    # Full advanced numeric parity was checked by the importer, not re-run here.
    with engine.connect() as conn:
        for table, flag in [('opta_performance_365d','advanced_available'),
                            ('understat_performance','us_available')]:
            n, usable = conn.execute(text(f'SELECT COUNT(*), SUM({flag}) FROM {table}')).one()
            if (n, usable) != expected[table]:
                raise ValueError(f'{table}: counts differ from verified import: {(n, usable)}')
            missing = conn.execute(text(f"""SELECT COUNT(*) FROM valuation_snapshots v
                LEFT JOIN {table} a ON a.player_id=v.player_id AND a.valuation_date=v.valuation_date
                WHERE a.player_id IS NULL""")).scalar_one()
            if missing:
                raise ValueError(f'{table}: missing {missing} valuation keys')
        mismatch = conn.execute(text("""SELECT COUNT(*) FROM retrospective_predictions r
            LEFT JOIN opta_performance_365d o ON o.player_id=r.player_id AND o.valuation_date=r.valuation_date
            WHERE o.player_id IS NULL OR o.advanced_available<>r.advanced_available""")).scalar_one()
        if mismatch:
            raise ValueError('Opta availability differs from frozen retrospective archive')
    print('Advanced tables verified: counts, availability, snapshot keys and frozen Opta flags.',flush=True)


def number(value):
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        raise HTTPException(503, 'Non-finite advanced statistics in database')
    return value


def advanced_payload(row):
    opta_ok = bool(row['advanced_available'])
    us_ok = bool(row['us_available'])
    opta = {k:number(row[k]) for k in OPTA}
    us = {k:number(row[k]) for k in US}
    for k in ('identity_mapped','advanced_available'):
        opta[k] = bool(opta[k])
    for k in ('us_identity_mapped','us_available','us_window_usable_90d','us_window_usable_365d'):
        us[k] = bool(us[k])
    # Keep coverage diagnostics even when unavailable. Never expose partial event sums as usable.
    for k in OPTA:
        if k.startswith('opta_') and k not in (
            'opta_expected_matches_365d','opta_matched_matches_365d','opta_usable_matches_365d',
            'opta_match_coverage','opta_minute_coverage','opta_minutes_ratio') and not opta_ok:
            opta[k] = None
    for k in US:
        if k.startswith(('us_xg_', 'us_xa_', 'us_goals_minus_xg_', 'us_assists_minus_xa_')):
            window = '90d' if k.endswith('_90d') else '365d'
            if not us_ok or not us['us_window_usable_'+window]:
                us[k] = None
    return {'player_id':str(row['player_id']), 'name':row['name'], 'club':row['club'],
            'position':row['position'], 'valuation_date':row['valuation_date'],
            'opta':opta, 'understat':us}


def create_app(engine, root=base.ROOT, expected_counts=base.COUNTS, expected_advanced=EXPECTED):
    app = base.create_app(engine, root, expected_counts)
    previous_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with previous_lifespan(application):
            verify_advanced(engine, expected_advanced)
            yield

    app.router.lifespan_context = lifespan
    app.version = '0.3.0'
    app.description += ' Includes historical Opta and Understat analytics.'

    @app.get('/api/v1/players/{player_id}/advanced', tags=['Advanced statistics'])
    def advanced(request:Request, player_id:str, as_of:date|None=None):
        cutoff=base.full_cutoff(request,as_of)
        rows=base.rows_query(request,SQL,{'player_id':base.player_key(player_id),'cutoff':cutoff})
        if not rows:
            raise HTTPException(404,'No advanced-statistics snapshot by selected archive date')
        return {'archive_cutoff':cutoff, 'latest':advanced_payload(rows[0]),
                'opta_note':OPTA_NOTE,'understat_note':US_NOTE,'data_source':'mysql'}

    @app.get('/api/v1/advanced/coverage', tags=['Advanced statistics'])
    def coverage(request:Request):
        rows=base.rows_query(request,COVERAGE_SQL,{})
        def summary(r):
            n=int(r['records'])
            out={'records':n}
            for k in ('opta','understat','both'):
                count=int(r[k+'_usable'] or 0)
                out[k+'_usable']=count
                out[k+'_coverage_pct']=100*count/n if n else None
            return out
        totals={k:sum(int(r[k] or 0) for r in rows) for k in ('records','opta_usable','understat_usable','both_usable')}
        return {'overall':summary(totals),'by_split':[{'split':r['split'],**summary(r)} for r in rows],
                'verification_scope':'startup advanced counts, keys and Opta flag agreement; importer verified numeric parity',
                'opta_note':OPTA_NOTE,'understat_note':US_NOTE,'data_source':'mysql'}
    return app


def main():
    password=getpass.getpass('MySQL password for transferiq_reader (not displayed): ')
    if not password:
        raise SystemExit('Password required')
    engine=create_engine(URL.create('mysql+pymysql',username='transferiq_reader',password=password,
                         host='127.0.0.1',port=3306,database='transferiq',query={'charset':'utf8mb4'}),
                         pool_pre_ping=True,pool_size=3,max_overflow=2,hide_parameters=True)
    uvicorn.run(create_app(engine),host='127.0.0.1',port=8000)


if __name__=='__main__':
    main()
