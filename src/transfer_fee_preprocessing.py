"""TransferIQ Phase 10A: audit reported fees and build pre-transfer candidates.

Run: python src/transfer_fee_preprocessing.py
A positive reported fee is NOT proof of a permanent transfer. Output candidates
require transaction-type verification before training a permanent-fee model.
No existing data or model files are changed. All cutoffs are by effective date,
not announcement date; this is retrospective estimation, not a verified forecast.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp('2017-07-01')
END = pd.Timestamp('2026-07-01')
MAX_SNAPSHOT_AGE = 180  # Initial conservative design, not tuned on test data.
TRANSFER_COLS = ['player_id', 'transfer_date', 'from_club_id', 'to_club_id',
                 'from_club_name', 'to_club_name', 'transfer_fee']


def dates(series):
    # Normalize to dates; tolerate trailing Z and UTC timestamps.
    cleaned = series.astype('string').str.replace(r'^(\d{4}-\d{2}-\d{2})Z$', r'\1', regex=True)
    return pd.to_datetime(cleaned, errors='coerce', utc=True).dt.tz_convert(None).dt.normalize()


def normalize_id(series):
    # CSV exporters can represent the same integer identifier as 123 or 123.0.
    text = series.astype('string').str.strip().str.replace(r'^(\d+)\.0+$', r'\1', regex=True)
    return text.where(text.str.fullmatch(r'\d+').fillna(False))


def build(root=ROOT):
    root = Path(root)
    raw, processed = root/'data'/'raw', root/'data'/'processed'
    report = root/'results'/'transfer_fee'
    report.mkdir(parents=True, exist_ok=True)
    # Explicitly avoid the transfer table's market_value_in_eur field: its
    # timestamp relative to a transfer is not independently established.
    header = pd.read_csv(raw/'transfers.csv', nrows=0).columns.tolist()
    print('Transfer CSV columns:', ', '.join(header))
    missing = set(TRANSFER_COLS) - set(header)
    if missing:
        raise ValueError(f'Missing transfer columns: {sorted(missing)}')
    t = pd.read_csv(raw/'transfers.csv', usecols=TRANSFER_COLS,
                    dtype={'player_id':'string', 'from_club_id':'string', 'to_club_id':'string'})
    s = pd.read_csv(processed/'pl_market_value_enriched.csv', dtype={'player_id':'string'})
    for col in ('player_id', 'from_club_id', 'to_club_id'):
        t[col] = normalize_id(t[col])
    s['player_id'] = normalize_id(s['player_id'])
    if s.player_id.isna().any():
        raise ValueError('Invalid player IDs in valuation snapshots.')
    s['valuation_date'] = dates(s['valuation_date'])
    if s.valuation_date.isna().any() or s.duplicated(['player_id','valuation_date']).any():
        raise ValueError('Invalid or duplicate valuation snapshots.')
    clubs = pd.read_csv(raw/'clubs.csv', usecols=['club_id','name'], dtype={'club_id':'string'})
    clubs['club_id'] = normalize_id(clubs['club_id'])
    clubs = clubs.dropna(subset=['club_id', 'name'])
    # The original preprocessing uses unambiguous club names to map historical IDs.
    aliases = clubs.groupby('name').filter(lambda g: g.club_id.nunique() == 1)
    club_map = aliases.drop_duplicates('name').set_index('name')['club_id']
    s['snapshot_club_id'] = s['club'].map(club_map).astype('string')
    s = s.rename(columns={'market_value_in_eur':'prior_market_value_in_eur', 'split':'snapshot_split'})
    t['transfer_date'] = dates(t['transfer_date'])
    t['reported_fee_eur'] = pd.to_numeric(t.pop('transfer_fee'), errors='coerce')
    t.loc[~np.isfinite(t.reported_fee_eur), 'reported_fee_eur'] = np.nan
    print('All raw transfer rows:', len(t))
    print('Invalid transfer dates:', int(t.transfer_date.isna().sum()))
    t = t.drop_duplicates().dropna(subset=['player_id','transfer_date']).copy()
    t = t[t.player_id.isin(s.player_id)].copy()
    # Identify multiple different moves on one day, and previous distinct move.
    # Use all available move dates before filtering to our target period.
    move_days = t[['player_id','transfer_date']].drop_duplicates().sort_values(['player_id','transfer_date'])
    move_days['previous_move_date'] = move_days.groupby('player_id').transfer_date.shift()
    t['same_day_multiple_moves'] = t.duplicated(['player_id','transfer_date'], keep=False)
    t = t.merge(move_days, on=['player_id','transfer_date'], validate='many_to_one')
    t = t[t.transfer_date.ge(START) & t.transfer_date.lt(END)].copy()
    t['transfer_season_start'] = t.transfer_date.dt.year - (t.transfer_date.dt.month < 7).astype(int)
    t['split'] = np.select([t.transfer_season_start.le(2022),t.transfer_season_start.eq(2023)],
                           ['train','validation'], default='test')
    t['fee_status'] = np.select([t.reported_fee_eur.gt(0), t.reported_fee_eur.eq(0), t.reported_fee_eur.lt(0)],
                                ['positive','zero','invalid_negative'], default='unknown')
    # Latest prior snapshot across all clubs, then confirm the seller. Do not
    # search backwards past a more recent conflicting club snapshot.
    j = pd.merge_asof(t.sort_values('transfer_date'), s.sort_values('valuation_date'),
                      by='player_id', left_on='transfer_date', right_on='valuation_date',
                      direction='backward', allow_exact_matches=False)
    j['snapshot_age_days'] = (j.transfer_date-j.valuation_date).dt.days
    seller_ok = j.from_club_id.notna() & j.snapshot_club_id.notna() & j.from_club_id.eq(j.snapshot_club_id).fillna(False)
    distinct_clubs = j.from_club_id.notna() & j.to_club_id.notna() & j.from_club_id.ne(j.to_club_id).fillna(False)
    intervening_move = j.previous_move_date.notna() & j.previous_move_date.ge(j.valuation_date)
    checks = [j.valuation_date.isna(), j.snapshot_age_days.gt(MAX_SNAPSHOT_AGE),
              ~seller_ok, ~distinct_clubs, j.same_day_multiple_moves, intervening_move]
    # numpy needs plain bool arrays rather than nullable pandas booleans.
    j['snapshot_status'] = np.select([x.fillna(False).to_numpy(dtype=bool) for x in checks],
        ['no_prior_snapshot','stale_snapshot','seller_mismatch','invalid_club_pair',
         'ambiguous_same_day_move','intervening_move'], default='eligible')
    j['transfer_type_status'] = 'unverified'
    eligible = j[j.snapshot_status.eq('eligible')].copy()
    candidates = eligible[eligible.fee_status.eq('positive')].copy()
    if len(candidates):
        assert candidates.valuation_date.lt(candidates.transfer_date).all()
        assert candidates.snapshot_age_days.between(1, MAX_SNAPSHOT_AGE).all()
    # Audit output contains labels and metadata; not an ML feature matrix.
    audit_cols = TRANSFER_COLS[:-1] + ['reported_fee_eur','fee_status','split',
        'valuation_date','snapshot_club_id','snapshot_age_days','previous_move_date',
        'snapshot_status','transfer_type_status']
    j[audit_cols].to_csv(report/'transfer_candidate_audit.csv', index=False)
    counts = pd.crosstab(eligible['split'], eligible['fee_status']).reindex(
        index=['train','validation','test'], columns=['positive','zero','unknown','invalid_negative'], fill_value=0)
    counts.to_csv(report/'eligible_fee_counts.csv')
    out = processed/'pl_transfer_fee_candidates.csv'
    candidates.sort_values(['transfer_date','player_id']).to_csv(out, index=False)
    print('\n=== SNAPSHOT AUDIT (target players, selected transfer dates) ===')
    print(j.snapshot_status.value_counts().to_string())
    print('\n=== ELIGIBLE MOVES BY REPORTED FEE STATUS ===')
    print(counts.to_string())
    print('\n=== POSITIVE-FEE CANDIDATE COVERAGE ===')
    print('Candidate rows:', len(candidates))
    print('Unique players:', candidates.player_id.nunique())
    if len(candidates):
        print('Snapshot age in days (median):', candidates.snapshot_age_days.median())
        # Inspect training-era fee labels only; test labels are not used for selection.
        print('Training positive fee summary (EUR millions):')
        print((candidates.loc[candidates.split.eq('train'),'reported_fee_eur']/1e6).describe().round(3).to_string())
        if 'advanced_available' in candidates:
            advanced = candidates.advanced_available.astype('string').str.lower().eq('true').fillna(False)
            print('Advanced availability by split:')
            print(candidates.assign(advanced=advanced).groupby('split').advanced.agg(['sum','count']).to_string())
    print('\nSaved candidate dataset:', out)
    print('Saved audit:', report)
    print('WARNING: transfer type unverified. Positive fees may include paid loans.')
    print('Zero fees do not establish free agency. Missing fees are not zero.')
    print('No model trained; original datasets and models unchanged.')
    return candidates, j


if __name__ == '__main__':
    build()
