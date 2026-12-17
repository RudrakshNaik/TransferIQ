"""TransferIQ Phase 3C. Save in database/ and run from the project root.
Default: validate local sources only. --import: insert into empty schema atomically.
Existing nonempty tables are never overwritten. Credentials are prompted, not saved.
"""
from pathlib import Path
import argparse
import getpass
import math
import sys
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text, URL

ROOT = Path(__file__).resolve().parents[1]
KEY = ['player_id', 'valuation_date']
COUNT = ['appearances_365d','minutes_played_365d','goals_365d','assists_365d','yellow_cards_365d','red_cards_365d']
RATE = ['goals_per90','assists_per90','yellow_cards_per90','red_cards_per90']
VAL = ['club_id','position','foot','height_in_cm','age','season_start','market_value_in_eur','dataset_split']
MONEY = ['prior_prediction_eur','v1_prediction_eur','basic_V2C_90d_eur','advanced_V2C_90d_eur','hybrid_V2C_90d_eur','basic_HGB_absolute_loss_eur','advanced_HGB_absolute_loss_eur','hybrid_HGB_absolute_loss_eur']
PRED = ['prior_date','advanced_available','route',*MONEY]
SCHEMA = {'players':['player_id','name'],'clubs':['club_id','club_name'], 'valuation_snapshots':KEY+VAL,'performance_365d':KEY+COUNT+RATE,'retrospective_predictions':KEY+PRED}
EXPECTED = {'players':1601,'valuation_snapshots':11126,'performance_365d':11126,'retrospective_predictions':2659}
ROUTES = {'advanced_history':2226,'basic_history':177,'v1_performance_only':256}


def require(ok, msg):
    if not bool(ok): raise ValueError(msg)


def integer(s, label, minimum=0):
    x = pd.to_numeric(s, errors='raise')
    require(x.notna().all() and np.isfinite(x).all() and x.ge(minimum).all() and x.mod(1).eq(0).all(), f'Invalid integers: {label}')
    return x.astype('int64')


def numeric(s, label, nullable=False, minimum=0):
    x = pd.to_numeric(s, errors='raise').astype(float)
    require(nullable or x.notna().all(), f'Missing values: {label}')
    require(np.isfinite(x.dropna()).all() and x.dropna().ge(minimum).all(), f'Invalid numbers: {label}')
    return x


def dates(s, label, nullable=False):
    x = pd.to_datetime(s, errors='raise')
    require(nullable or x.notna().all(), f'Missing dates: {label}')
    require(x.dropna().eq(x.dropna().dt.normalize()).all(), f'Non-date timestamps: {label}')
    return x.dt.date


def names(s, label, maxlen=255, nullable=False):
    require(nullable or s.notna().all(), f'Missing text: {label}')
    x = s.dropna().astype(str)
    require(x.str.strip().ne('').all() and x.str.len().le(maxlen).all(), f'Invalid text: {label}')
    return s


def prepare(root=ROOT, verify_counts=True):
    # Reuse the same hash and archive validation as the running FastAPI backend.
    sys.path.insert(0, str(root))
    from backend.main import load_archive
    archive = load_archive(root)
    return prepare_frames(root, archive, verify_counts)


def prepare_frames(root, archive, verify_counts=True):
    cols = KEY + ['name','club','position','foot','height_in_cm','age','season_start','market_value_in_eur','split','advanced_available'] + COUNT + RATE
    s = pd.read_csv(root/'data/processed/pl_market_value_enriched.csv', usecols=cols, keep_default_na=True)
    s['player_id'] = integer(s.player_id,'player_id',1)
    s['valuation_date'] = dates(s.valuation_date,'valuation_date')
    require(not s.duplicated(KEY).any(), 'Duplicate valuation keys')
    for c in ['name','club','position','foot']:
        names(s[c],c,50 if c=='position' else 30 if c=='foot' else 255,c=='foot')
    require(s.groupby('player_id').name.nunique().eq(1).all(),'Conflicting player names')
    clubs = pd.read_csv(root/'data/raw/clubs.csv',usecols=['club_id','name']).rename(columns={'name':'club_name'})
    clubs = clubs[clubs.club_name.isin(s.club.unique())].copy().drop_duplicates()
    clubs['club_id'] = integer(clubs.club_id,'club_id',1)
    require(not clubs.duplicated('club_name').any() and not clubs.duplicated('club_id').any(),'Ambiguous club identity; no guessed IDs')
    s['club_id'] = s.club.map(clubs.set_index('club_name').club_id)
    s['club_id'] = integer(s.club_id,'mapped club_id',1)
    s['market_value_in_eur'] = integer(s.market_value_in_eur,'market value',1)
    s['season_start'] = integer(s.season_start,'season',2017)
    actual_season = s.valuation_date.map(lambda d: d.year-(d.month<7))
    require(s.season_start.eq(actual_season).all() and s.season_start.le(2025).all(),'Unexpected season/date')
    s['dataset_split'] = np.select([s.season_start.le(2022),s.season_start.eq(2023)],['train','validation'],default='test')
    require(s.dataset_split.eq(s.split).all(),'Split mismatch')
    s['age'] = numeric(s.age,'age')
    s['height_in_cm'] = numeric(s.height_in_cm,'height',True,minimum=1)
    for c in COUNT: s[c] = integer(s[c],c)
    for c in RATE: s[c] = numeric(s[c],c,True)
    flags = s.advanced_available.astype(str).str.strip().str.lower()
    require(flags.isin(['true','false','1','0']).all(),'Invalid advanced flags in source')
    s['advanced_available'] = flags.isin(['true','1']).astype(int)
    p = archive.copy()
    p['player_id'] = integer(p.player_id,'prediction player_id',1)
    p['valuation_date'] = dates(p.valuation_date,'prediction date')
    p['prior_date'] = dates(p.prior_date,'prior date',True)
    p['advanced_available'] = p.advanced_available.astype(int)
    require(not p.duplicated(KEY).any(),'Duplicate prediction keys')
    for c in MONEY: p[c] = numeric(p[c],c,c not in ['v1_prediction_eur','hybrid_V2C_90d_eur','hybrid_HGB_absolute_loss_eur'])
    test = s[s.split.eq('test')]
    require(set(map(tuple,p[KEY].to_numpy()))==set(map(tuple,test[KEY].to_numpy())),'Prediction keys differ from source test keys')
    compare = ['name','club','position','market_value_in_eur','advanced_available']
    check = p.merge(test[KEY+compare],on=KEY,validate='one_to_one',suffixes=('_pred','_source'))
    for c in compare: require(check[c+'_pred'].eq(check[c+'_source']).all(),f'Prediction/source mismatch: {c}')
    # Verify the previous published snapshot from the complete processed history.
    hist = s.sort_values(KEY).copy()
    hist['expected_prior_date'] = hist.groupby('player_id').valuation_date.shift()
    hist['expected_prior_eur'] = hist.groupby('player_id').market_value_in_eur.shift()
    check = p.merge(hist[KEY+['expected_prior_date','expected_prior_eur']],on=KEY,validate='one_to_one')
    require((check.prior_date.eq(check.expected_prior_date) | (check.prior_date.isna() & check.expected_prior_date.isna())).all(),'Prior dates mismatch')
    require(np.allclose(check.prior_prediction_eur,check.expected_prior_eur,equal_nan=True,rtol=0,atol=.01),'Prior values mismatch')
    has = p.prior_prediction_eur.notna(); common = has & p.advanced_available.eq(1)
    require(p.route.eq(np.select([common,has],['advanced_history','basic_history'],default='v1_performance_only')).all(),'Invalid route')
    for config in ['V2C_90d','HGB_absolute_loss']:
        b,a,h = [f'{tier}_{config}_eur' for tier in ['basic','advanced','hybrid']]
        require(p[b].notna().eq(has).all() and p[a].notna().eq(common).all(),f'Invalid coverage: {config}')
        expected = p.v1_prediction_eur.copy(); expected.loc[has]=p.loc[has,b]; expected.loc[common]=p.loc[common,a]
        require(np.allclose(expected,p[h],rtol=1e-9,atol=.01),f'Invalid hybrid: {config}')
    tables = {'players':s[SCHEMA['players']].drop_duplicates(), 'clubs':clubs[SCHEMA['clubs']], 'valuation_snapshots':s[SCHEMA['valuation_snapshots']], 'performance_365d':s[SCHEMA['performance_365d']], 'retrospective_predictions':p[SCHEMA['retrospective_predictions']]}
    if verify_counts:
        for t,n in EXPECTED.items(): require(len(tables[t])==n,f'{t}: expected {n}, got {len(tables[t])}')
        require(p.route.value_counts().to_dict()==ROUTES,'Unexpected route counts')
    return tables


def records(df):
    return [{k: None if pd.isna(v) else v.item() if isinstance(v,np.generic) else v for k,v in r.items()} for r in df.to_dict('records')]


def compare_rows(expected, actual, table):
    keys = SCHEMA[table][:1 if table in ('players','clubs') else 2]
    def keyed(rows): return {tuple(r[k] for k in keys):r for r in rows}
    e,a = keyed(expected),keyed(actual)
    require(len(e)==len(expected) and len(a)==len(actual) and e.keys()==a.keys(), f'{table}: read-back key mismatch')
    for key,row in e.items():
        for col,x in row.items():
            y=a[key][col]
            if isinstance(x,float):
                ok=y is not None and math.isclose(x,float(y),rel_tol=1e-12,abs_tol=1e-9)
            else: ok=x==y
            require(ok,f'{table}: read-back mismatch at {key}, {col}')


def migrate(engine,tables):
    # DML only, on existing InnoDB tables. All inserts and verification share one transaction.
    with engine.begin() as conn:
        # Cooperative lock protects against simultaneous runs of this importer.
        lock = conn.execute(text("SELECT GET_LOCK('transferiq_phase3c_import', 10)")).scalar_one()
        require(lock==1,'Could not acquire import lock')
        try:
            counts = {t:conn.execute(text(f'SELECT COUNT(*) FROM `{t}`')).scalar_one() for t in tables}
            require(all(n==0 for n in counts.values()) or all(counts[t]==len(tables[t]) for t in tables),'Database is partly populated or differs; no automatic overwrite')
            empty = all(n==0 for n in counts.values())
            for t,df in tables.items():
                data = records(df)
                columns = SCHEMA[t]
                fields = ','.join(f'`{c}`' for c in columns)
                if empty:
                    stmt=text(f'INSERT INTO `{t}` ({fields}) VALUES ('+','.join(':'+c for c in columns)+')')
                    for i in range(0,len(data),1000): conn.execute(stmt,data[i:i+1000])
                actual = [dict(r) for r in conn.execute(text(f'SELECT {fields} FROM `{t}`')).mappings()]
                compare_rows(data,actual,t)
                print(f'{t:28} {len(actual):6,} verified')
            # Commit while holding the cooperative lock (rollback on exceptions).
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        # Connection closes on context exit. Explicit release on separate connection is
        # not valid for a session lock, so engine disposal below closes this session.
    return empty


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--import',dest='do_import',action='store_true')
    args=parser.parse_args()
    tables=prepare()
    print('Local source validation passed:')
    for t,df in tables.items(): print(f'{t:28} {len(df):6,}')
    if not args.do_import:
        print('Dry run only. No database connection or writes.'); return
    password=getpass.getpass('MySQL password for transferiq_loader (not displayed): ')
    require(bool(password),'Password required')
    engine=create_engine(URL.create('mysql+pymysql',username='transferiq_loader',password=password,host='127.0.0.1',port=3306,database='transferiq',query={'charset':'utf8mb4'}), pool_pre_ping=True)
    try:
        inserted=migrate(engine,tables)
    finally:
        engine.dispose()
    print('Import committed successfully.' if inserted else 'Existing database matches sources; no changes made.')
    print('Source CSVs and trained models unchanged.')


if __name__=='__main__':
    try: main()
    except Exception as exc:
        # SQLAlchemy exceptions may include row data, but never print credentials.
        print(f'Import stopped: {type(exc).__name__}: {getattr(exc,"orig",exc)}',file=sys.stderr)
        sys.exit(1)
