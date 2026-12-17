"""TransferIQ Phase 3A: read-only historical valuation API.
Save as backend/main.py, run from project root:
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
No model fitting, deserialization, or writes to project data.
"""
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
import hashlib
import json
import math
import unicodedata

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'market_value_in_eur'
V1 = 'v1_prediction_eur'
PRIOR = 'prior_prediction_eur'
V2 = 'hybrid_V2C_90d_eur'
ABS = 'hybrid_HGB_absolute_loss_eur'
BASIC = 'basic_V2C_90d_eur'
ADVANCED = 'advanced_V2C_90d_eur'
NOTE = ('Historical retrospective archive, not a live forecast or fresh independent test. '
        'V2C was selected after reviewing these seasons; V1 fallback is performance-only.')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', str(text).casefold())
                   if not unicodedata.combining(c))


def load_archive(root):
    folder = root / 'results' / 'market_value_v2'
    frozen = folder / 'frozen_candidate'
    source = frozen / 'retrospective' / 'predictions.csv'
    manifest = json.loads((frozen / 'manifest.json').read_text(encoding='utf-8'))
    policy = json.loads((folder / 'explainability' / 'dashboard_policy.json').read_text(encoding='utf-8'))
    require(policy['dashboard_candidate'] == 'V2C_90d', 'Unexpected dashboard candidate')
    require(policy['bundle_sha256'] == manifest['bundle_sha256'] == sha256(root / 'models' / 'market_value_v2_frozen.joblib'), 'Frozen bundle hash mismatch')
    require(sha256(source) == policy['retrospective_predictions_sha256'], 'Prediction archive hash mismatch')
    require(sha256(root / 'data' / 'processed' / 'pl_market_value_enriched.csv') == manifest['source_hashes']['enriched_csv'], 'Enriched source hash mismatch')
    df = pd.read_csv(source, dtype={'player_id': 'string'})
    required = ['player_id','name','club','position','valuation_date','prior_date','route','advanced_available',TARGET,V1,PRIOR,V2,ABS,BASIC,ADVANCED]
    require(set(required).issubset(df.columns), 'Archive schema is incomplete')
    require(not df.empty, 'Empty prediction archive')
    df['valuation_date'] = pd.to_datetime(df.valuation_date, errors='raise')
    df['prior_date'] = pd.to_datetime(df.prior_date, errors='raise')
    require(not df[['player_id','valuation_date','name','club','position']].isna().any().any(), 'Missing record identity')
    require(not df.duplicated(['player_id','valuation_date']).any(), 'Duplicate player/date keys')
    require(df.valuation_date.eq(df.valuation_date.dt.normalize()).all(), 'Unexpected timestamp granularity')
    flags = df.advanced_available.astype(str).str.lower().str.strip()
    require(flags.isin(['true','false','1','0']).all(), 'Invalid advanced availability')
    df['advanced_available'] = flags.isin(['true','1'])
    for col in [TARGET,V1,PRIOR,V2,ABS,BASIC,ADVANCED]:
        df[col] = pd.to_numeric(df[col], errors='raise')
        vals = df[col].dropna()
        require(np.isfinite(vals).all() and vals.ge(0).all(), f'Invalid EUR values: {col}')
    require(df[[TARGET,V1,V2,ABS]].notna().all().all(), 'Missing required prediction')
    has = df[PRIOR].notna()
    common = has & df.advanced_available
    require(df.loc[has,PRIOR].gt(0).all(), 'Prior valuation must be positive')
    require(df.prior_date.notna().eq(has).all() and df.loc[has,'prior_date'].lt(df.loc[has,'valuation_date']).all(), 'Prior date must precede target')
    expected = np.select([common,has], ['advanced_history','basic_history'], default='v1_performance_only')
    require(np.array_equal(df.route.to_numpy(), expected), 'Prediction route mismatch')
    require(df[BASIC].notna().eq(has).all() and df[ADVANCED].notna().eq(common).all(), 'Candidate coverage mismatch')
    predicted = df[V1].copy()
    predicted.loc[has] = df.loc[has,BASIC]
    predicted.loc[common] = df.loc[common,ADVANCED]
    require(np.allclose(predicted,df[V2],rtol=1e-9,atol=.01), 'Hybrid prediction mismatch')
    df['prior_or_v1_eur'] = df[PRIOR].fillna(df[V1])
    df['search_name'] = df.name.map(normalize)
    df['search_club'] = df.club.map(normalize)
    df['search_position'] = df.position.map(normalize)
    return df.sort_values(['valuation_date','player_id']).reset_index(drop=True)


def amount(value):
    return None if pd.isna(value) else float(value)


def snapshot(row, cutoff=None):
    target = float(row[TARGET])
    prior = amount(row[PRIOR])
    v1, v2 = float(row[V1]), float(row[V2])
    result = {'player_id':str(row.player_id), 'name':str(row['name']), 'club':str(row.club),
              'position':str(row.position), 'valuation_date':row.valuation_date.date().isoformat(),
              'prior_date':None if pd.isna(row.prior_date) else row.prior_date.date().isoformat(),
              'route':str(row.route), 'advanced_available':bool(row.advanced_available),
              'published_value_eur':target, 'previous_value_eur':prior,
              'v1_estimate_eur':v1, 'v2_hybrid_eur':v2,
              'predicted_change_eur':None if prior is None else v2-prior,
              'v1_absolute_error_eur':abs(v1-target), 'v2_absolute_error_eur':abs(v2-target)}
    if cutoff is not None:
        result['days_before_archive_cutoff'] = (cutoff-row.valuation_date).days
    return result


def metrics(frame, column):
    actual = frame[TARGET].to_numpy(dtype=float)/1e6
    error = frame[column].to_numpy(dtype=float)/1e6 - actual
    sst = float(np.sum((actual-actual.mean())**2))
    return {'model':column.removesuffix('_eur'), 'rows':len(frame),
            'mae_eur_m':float(np.abs(error).mean()),
            'rmse_eur_m':float(np.sqrt(np.mean(error**2))),
            'median_ae_eur_m':float(np.median(np.abs(error))),
            'r2':None if sst <= 0 else float(1-np.sum(error**2)/sst),
            'mean_signed_error_eur_m':float(error.mean())}


def resolve_cutoff(df, as_of):
    if as_of is None:
        return df.valuation_date.max()
    # Compare native dates before conversion, also rejecting dates outside pandas range.
    if not df.valuation_date.min().date() <= as_of <= df.valuation_date.max().date():
        raise HTTPException(422, 'as_of must be within the historical archive date range')
    return pd.Timestamp(as_of)


def create_app(root=ROOT):
    @asynccontextmanager
    async def lifespan(app):
        app.state.archive = load_archive(Path(root))
        yield

    app = FastAPI(title='TransferIQ API', version='0.1.0', description=NOTE, lifespan=lifespan)

    @app.get('/api/v1/health')
    def health(request: Request):
        return {'status':'ok','archive_verified':True,'mode':'historical_read_only',
                'records':len(request.app.state.archive)}

    @app.get('/api/v1/overview')
    def overview(request: Request):
        df = request.app.state.archive
        return {'records':len(df),'unique_players':int(df.player_id.nunique()),
                'archive_start':df.valuation_date.min().date().isoformat(),
                'archive_end':df.valuation_date.max().date().isoformat(),
                'history_coverage_pct':float(df[PRIOR].notna().mean()*100),
                'routes':{str(k):int(v) for k,v in df.route.value_counts().items()},
                'v1_metrics':metrics(df,V1),'v2_metrics':metrics(df,V2),'note':NOTE}

    @app.get('/api/v1/players')
    def players(request: Request, q: str = Query('',max_length=100),
                club: str = Query('',max_length=100), position: str = Query('',max_length=50),
                as_of: date | None = None, max_age_days: int = Query(180,ge=0,le=3650),
                limit: int = Query(20,ge=1,le=100), offset: int = Query(0,ge=0)):
        df = request.app.state.archive
        cutoff = resolve_cutoff(df,as_of)
        latest = df[df.valuation_date.le(cutoff)].drop_duplicates('player_id',keep='last')
        latest = latest[(cutoff-latest.valuation_date).dt.days.le(max_age_days)]
        if q.strip(): latest = latest[latest.search_name.str.contains(normalize(q.strip()),regex=False)]
        if club.strip(): latest = latest[latest.search_club.str.contains(normalize(club.strip()),regex=False)]
        if position.strip(): latest = latest[latest.search_position.eq(normalize(position.strip()))]
        latest = latest.sort_values(['search_name','player_id'])
        return {'archive_cutoff':cutoff.date().isoformat(),'total':len(latest),'offset':offset,'limit':limit,
                'items':[snapshot(r,cutoff) for _,r in latest.iloc[offset:offset+limit].iterrows()], 'note':NOTE}

    @app.get('/api/v1/players/{player_id}')
    def player(request: Request, player_id: str, as_of: date | None = None):
        df = request.app.state.archive
        cutoff = resolve_cutoff(df,as_of)
        hist = df[df.player_id.eq(player_id) & df.valuation_date.le(cutoff)]
        if hist.empty: raise HTTPException(404,'No player record by selected archive date')
        return {'latest':snapshot(hist.iloc[-1],cutoff),'history_records':len(hist),'note':NOTE}

    @app.get('/api/v1/players/{player_id}/history')
    def history(request: Request, player_id: str, as_of: date | None = None):
        df = request.app.state.archive
        cutoff = resolve_cutoff(df,as_of)
        hist = df[df.player_id.eq(player_id) & df.valuation_date.le(cutoff)]
        if hist.empty: raise HTTPException(404,'No player record by selected archive date')
        return {'player_id':player_id,'archive_cutoff':cutoff.date().isoformat(),
                'items':[snapshot(r,cutoff) for _,r in hist.iterrows()],'note':NOTE}

    @app.get('/api/v1/evaluation')
    def evaluation(request: Request):
        df = request.app.state.archive
        rows = [metrics(df,c) for c in (V2,ABS,'prior_or_v1_eur',V1)]
        return {'cohort':'all_records','evaluation_type':'retrospective','metrics':sorted(rows,key=lambda r:r['mae_eur_m']), 'note':NOTE}

    return app


app = create_app()
