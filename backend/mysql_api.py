"""TransferIQ Phase 3D: read-only MySQL API. Save as backend/mysql_api.py.
Run from the project root: python -m backend.mysql_api
The original backend/main.py and frozen sources remain unchanged.
"""
from contextlib import asynccontextmanager
from datetime import date
import getpass
import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from sqlalchemy import create_engine, text, URL
from sqlalchemy.exc import SQLAlchemyError
import uvicorn

from .main import (ROOT, TARGET, V1, PRIOR, V2, ABS, BASIC, ADVANCED,
                   NOTE, load_archive, normalize, metrics, snapshot, resolve_cutoff)

COUNTS = {'players':1601, 'clubs':32, 'valuation_snapshots':11126,
          'performance_365d':11126, 'retrospective_predictions':2659}
MONEY = [TARGET,V1,PRIOR,V2,ABS,BASIC,ADVANCED,
         'basic_HGB_absolute_loss_eur','advanced_HGB_absolute_loss_eur']
IDENTITY = ['player_id','valuation_date','name','club','position','prior_date','route','advanced_available']
ARCHIVE_SQL = '''SELECT r.player_id, p.name, c.club_name AS club, v.position,
    r.valuation_date, r.prior_date, r.route, r.advanced_available,
    v.market_value_in_eur, r.prior_prediction_eur, r.v1_prediction_eur,
    r.basic_V2C_90d_eur, r.advanced_V2C_90d_eur, r.hybrid_V2C_90d_eur,
    r.basic_HGB_absolute_loss_eur, r.advanced_HGB_absolute_loss_eur,
    r.hybrid_HGB_absolute_loss_eur
FROM retrospective_predictions r
JOIN valuation_snapshots v ON v.player_id=r.player_id AND v.valuation_date=r.valuation_date
JOIN players p ON p.player_id=v.player_id
JOIN clubs c ON c.club_id=v.club_id'''
VALUATIONS_SQL = '''SELECT v.valuation_date, c.club_name AS club, v.position,
    v.market_value_in_eur, v.dataset_split, v.season_start,
    r.v1_prediction_eur, r.hybrid_V2C_90d_eur, r.route
FROM valuation_snapshots v JOIN clubs c ON c.club_id=v.club_id
LEFT JOIN retrospective_predictions r ON r.player_id=v.player_id AND r.valuation_date=v.valuation_date
WHERE v.player_id=:player_id AND v.valuation_date<=:cutoff
ORDER BY v.valuation_date'''
PERFORMANCE_SQL = '''SELECT v.valuation_date, c.club_name AS club, v.position,
    v.age, f.appearances_365d, f.minutes_played_365d, f.goals_365d, f.assists_365d,
    f.yellow_cards_365d, f.red_cards_365d, f.goals_per90, f.assists_per90,
    f.yellow_cards_per90, f.red_cards_per90
FROM valuation_snapshots v JOIN clubs c ON c.club_id=v.club_id
JOIN performance_365d f ON f.player_id=v.player_id AND f.valuation_date=v.valuation_date
WHERE v.player_id=:player_id AND v.valuation_date<=:cutoff
ORDER BY v.valuation_date DESC LIMIT 1'''


def archive(engine, where='', params=None):
    # where is an internal constant, never user-provided SQL.
    with engine.connect() as conn:
        df = pd.read_sql_query(text(ARCHIVE_SQL+' '+where), conn, params=params or {})
    df['player_id'] = df.player_id.astype(str)
    for c in ['valuation_date','prior_date']:
        df[c] = pd.to_datetime(df[c], errors='raise')
    df['advanced_available'] = df.advanced_available.astype(bool)
    for c in MONEY: df[c] = pd.to_numeric(df[c],errors='raise').astype(float)
    df['prior_or_v1_eur'] = df[PRIOR].fillna(df[V1])
    for c in ['name','club','position']: df['search_'+c] = df[c].map(normalize)
    return df.sort_values(['valuation_date','player_id']).reset_index(drop=True)


def verify_database(engine, root=ROOT, expected_counts=COUNTS):
    source = load_archive(Path(root))  # verifies source and frozen hashes; not served to clients
    with engine.connect() as conn:
        counts = {t:int(conn.execute(text(f'SELECT COUNT(*) FROM `{t}`')).scalar_one()) for t in expected_counts}
        bounds = conn.execute(text('SELECT MIN(valuation_date), MAX(valuation_date) FROM valuation_snapshots')).one()
    if counts != expected_counts: raise ValueError(f'Database counts mismatch: {counts}')
    db = archive(engine)
    for frame in (source,db):
        if frame.duplicated(['player_id','valuation_date']).any(): raise ValueError('Duplicate archive key')
    # Match all exposed archive values, including both frozen model families.
    a = source.sort_values(['valuation_date','player_id']).reset_index(drop=True)
    # Compare identical calendar timestamps at a common resolution.
    # MySQL DATE values and CSV dates may have different pandas time units.
    left = a[IDENTITY].copy()
    right = db[IDENTITY].copy()
    for frame in (left, right):
        frame['player_id'] = frame['player_id'].astype(str)
        for c in ('valuation_date', 'prior_date'):
            frame[c] = pd.to_datetime(frame[c], errors='raise').astype('datetime64[ns]')
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
    for c in MONEY:
        if not np.allclose(a[c].to_numpy(dtype=float),db[c].to_numpy(dtype=float),rtol=1e-12,atol=1e-8,equal_nan=True):
            raise ValueError(f'Database prediction archive mismatch: {c}')
    return counts, (pd.Timestamp(bounds[0]).date(),pd.Timestamp(bounds[1]).date())


def read_archive(request, where='', params=None):
    try: return archive(request.app.state.engine,where,params)
    except SQLAlchemyError: raise HTTPException(503,'Database temporarily unavailable') from None


def rows_query(request,sql,params):
    try:
        with request.app.state.engine.connect() as conn:
            return [dict(row) for row in conn.execute(text(sql),params).mappings()]
    except SQLAlchemyError: raise HTTPException(503,'Database temporarily unavailable') from None


def full_cutoff(request,as_of):
    lo,hi = request.app.state.bounds
    if as_of is None: return hi
    if not lo<=as_of<=hi: raise HTTPException(422,'as_of must be within the historical valuation date range')
    return as_of


def player_key(player_id):
    # Reject arbitrary strings and oversized unsigned integers; preserve old 404 behaviour.
    if not player_id.isascii() or not player_id.isdigit() or len(player_id)>19:
        raise HTTPException(404,'No player record by selected archive date')
    key=int(player_id)
    if key<=0 or str(key)!=player_id: raise HTTPException(404,'No player record by selected archive date')
    return key


def create_app(engine, root=ROOT, expected_counts=COUNTS):
    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.engine=engine
            app.state.counts,app.state.bounds=verify_database(engine,root,expected_counts)
            # Only the integrity check reads the CSV. All endpoints retrieve MySQL rows.
            yield
        finally: engine.dispose()

    app=FastAPI(title='TransferIQ API',version='0.2.0',description=NOTE+' MySQL read-only backend.',lifespan=lifespan)

    @app.get('/api/v1/health')
    def health(request:Request):
        result=rows_query(request,'SELECT COUNT(*) AS records FROM retrospective_predictions',{})[0]
        if result['records']!=request.app.state.counts['retrospective_predictions']:
            raise HTTPException(503,'Archive count changed; restart and reverify')
        return {'status':'ok','archive_verified':True,'verification_scope':'startup source parity',
                'mode':'historical_read_only','data_source':'mysql','records':result['records']}

    @app.get('/api/v1/overview')
    def overview(request:Request):
        df=read_archive(request)
        return {'records':len(df),'unique_players':int(df.player_id.nunique()),
                'archive_start':df.valuation_date.min().date().isoformat(),'archive_end':df.valuation_date.max().date().isoformat(),
                'history_coverage_pct':float(df[PRIOR].notna().mean()*100),
                'routes':{str(k):int(v) for k,v in df.route.value_counts().items()},
                'v1_metrics':metrics(df,V1),'v2_metrics':metrics(df,V2),'note':NOTE,'data_source':'mysql'}

    @app.get('/api/v1/players')
    def players(request:Request,q:str=Query('',max_length=100),club:str=Query('',max_length=100),
                position:str=Query('',max_length=50),as_of:date|None=None,max_age_days:int=Query(180,ge=0,le=3650),
                limit:int=Query(20,ge=1,le=100),offset:int=Query(0,ge=0)):
        df=read_archive(request)
        cutoff=resolve_cutoff(df,as_of)
        latest=df[df.valuation_date.le(cutoff)].drop_duplicates('player_id',keep='last')
        latest=latest[(cutoff-latest.valuation_date).dt.days.le(max_age_days)]
        if q.strip(): latest=latest[latest.search_name.str.contains(normalize(q.strip()),regex=False)]
        if club.strip(): latest=latest[latest.search_club.str.contains(normalize(club.strip()),regex=False)]
        if position.strip(): latest=latest[latest.search_position.eq(normalize(position.strip()))]
        latest=latest.sort_values(['search_name','player_id'])
        return {'archive_cutoff':cutoff.date().isoformat(),'total':len(latest),'offset':offset,'limit':limit,
                'items':[snapshot(r,cutoff) for _,r in latest.iloc[offset:offset+limit].iterrows()],'note':NOTE}

    def history_frame(request,player_id,as_of):
        # Date bounds use the same retrospective archive as the original endpoint.
        b=rows_query(request,'SELECT MIN(valuation_date) AS lo, MAX(valuation_date) AS hi FROM retrospective_predictions',{})[0]
        lo,hi=pd.Timestamp(b['lo']),pd.Timestamp(b['hi'])
        cutoff=hi if as_of is None else pd.Timestamp(as_of) if lo.date()<=as_of<=hi.date() else None
        if cutoff is None: raise HTTPException(422,'as_of must be within the historical archive date range')
        hist=read_archive(request,'WHERE r.player_id=:player_id AND r.valuation_date<=:cutoff',{'player_id':player_key(player_id),'cutoff':cutoff.date()})
        if hist.empty: raise HTTPException(404,'No player record by selected archive date')
        return hist,cutoff

    @app.get('/api/v1/players/{player_id}')
    def player(request:Request,player_id:str,as_of:date|None=None):
        hist,cutoff=history_frame(request,player_id,as_of)
        return {'latest':snapshot(hist.iloc[-1],cutoff),'history_records':len(hist),'note':NOTE}

    @app.get('/api/v1/players/{player_id}/history')
    def history(request:Request,player_id:str,as_of:date|None=None):
        hist,cutoff=history_frame(request,player_id,as_of)
        return {'player_id':player_id,'archive_cutoff':cutoff.date().isoformat(),'items':[snapshot(r,cutoff) for _,r in hist.iterrows()],'note':NOTE}

    @app.get('/api/v1/evaluation')
    def evaluation(request:Request):
        df=read_archive(request)
        result=[metrics(df,c) for c in (V2,ABS,'prior_or_v1_eur',V1)]
        return {'cohort':'all_records','evaluation_type':'retrospective','metrics':sorted(result,key=lambda r:r['mae_eur_m']),'note':NOTE}

    @app.get('/api/v1/players/{player_id}/valuations')
    def valuations(request:Request,player_id:str,as_of:date|None=None):
        cutoff=full_cutoff(request,as_of)
        items=rows_query(request,VALUATIONS_SQL,{'player_id':player_key(player_id),'cutoff':cutoff})
        if not items: raise HTTPException(404,'No player valuation by selected archive date')
        return {'player_id':player_id,'archive_cutoff':cutoff,'items':items,
                'note':'Full historical published valuations. Prediction fields are null outside the retrospective archive.'}

    @app.get('/api/v1/players/{player_id}/performance')
    def performance(request:Request,player_id:str,as_of:date|None=None):
        cutoff=full_cutoff(request,as_of)
        items=rows_query(request,PERFORMANCE_SQL,{'player_id':player_key(player_id),'cutoff':cutoff})
        if not items: raise HTTPException(404,'No recorded performance by selected archive date')
        return {'player_id':player_id,'archive_cutoff':cutoff,'latest':items[0],
                'note':'Recorded Premier League performance in the 365 days strictly before the valuation snapshot, not current-season live statistics.'}
    return app


def main():
    password=getpass.getpass('MySQL password for transferiq_reader (not displayed): ')
    if not password: raise SystemExit('Password required')
    engine=create_engine(URL.create('mysql+pymysql',username='transferiq_reader',password=password,
                         host='127.0.0.1',port=3306,database='transferiq',query={'charset':'utf8mb4'}),
                         pool_pre_ping=True,pool_size=3,max_overflow=2,hide_parameters=True)
    uvicorn.run(create_app(engine),host='127.0.0.1',port=8000)

if __name__=='__main__': main()
