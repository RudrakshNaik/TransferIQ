"""TransferIQ: focused Opta audit, including 2016/17 lookback data.
Run: python src/audit_opta_quality.py
Reads selected columns in batches; does not modify source files.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OPTA = ROOT / 'data' / 'supplementary' / 'opta'
SEASONS = [f'{y}-{y+1}' for y in range(2016, 2026)]
BATCH = 32768
METRICS = ['minsPlayed', 'goals', 'goalAssist', 'totalPass', 'accuratePass',
           'duelWon', 'duelLost', 'totalTackle', 'interception', 'saves',
           'progressiveCarries', 'touches']


def parse_dates(values):
    text = values.astype('string').str.strip()
    text = text.str.replace(r'^(\d{4}-\d{2}-\d{2})Z$', r'\1', regex=True)
    return pd.to_datetime(text, errors='coerce', format='mixed', utc=True).dt.normalize()


def select_batches(path, columns, filters):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    file = pq.ParquetFile(path)
    for batch in file.iter_batches(columns=columns, batch_size=BATCH, use_threads=False):
        mask = None
        for field, allowed in filters.items():
            array = batch.column(batch.schema.get_field_index(field))
            part = pc.is_in(array, value_set=pa.array(allowed, type=array.type))
            mask = part if mask is None else pc.and_(mask, part)
        if mask is not None:
            batch = batch.filter(mask)
        if batch.num_rows:
            yield batch.to_pandas()


def summarize_matches(m, fixtures, profiles):
    print('\n=== DATE CHECK ===')
    m['date'] = parse_dates(m['match_date'])
    fixtures['fixture_date'] = parse_dates(fixtures['match_date'])
    print('Player-match dates still invalid:', int(m['date'].isna().sum()))
    print('Parsed date range:', m['date'].min(), 'to', m['date'].max())
    print('Fixture dates invalid:', int(fixtures['fixture_date'].isna().sum()))
    counts = fixtures.groupby('match_id')['fixture_date'].nunique()
    conflicting = counts[counts > 1].index
    print('Fixture IDs with conflicting dates:', len(conflicting))
    lookup = fixtures.dropna(subset=['match_id', 'fixture_date'])
    lookup = lookup[~lookup['match_id'].isin(conflicting)].drop_duplicates('match_id')
    fd = m['match_id'].map(lookup.set_index('match_id')['fixture_date'])
    both = m['date'].notna() & fd.notna()
    print('Rows with no usable fixture date:', int(fd.isna().sum()))
    print('Date disagreements:', int((both & m['date'].ne(fd)).sum()))
    print('Invalid player dates recoverable from fixtures:', int((m['date'].isna() & fd.notna()).sum()))

    print('\n=== MATCH PARTICIPATION ===')
    for metric in METRICS:
        m[metric] = pd.to_numeric(m[metric], errors='coerce')
    played = m['minsPlayed'].gt(0).fillna(False)
    print('Rows with positive minutes:', int(played.sum()))
    print('Rows with zero minutes:', int(m['minsPlayed'].eq(0).sum()))
    print('Rows with unknown minutes:', int(m['minsPlayed'].isna().sum()))
    other_stats = [c for c in METRICS if c != 'minsPlayed']
    print('Unknown minutes but at least one non-null selected stat:', int((m['minsPlayed'].isna() & m[other_stats].notna().any(axis=1)).sum()))
    print('\nTeam position vs minutes availability:')
    print(pd.crosstab(m['team_position'].astype('string').fillna('Unknown'), played.rename('positive_minutes')).to_string())
    print('\nMissing % among confirmed playing records:')
    print((m.loc[played, METRICS].isna().mean()*100).round(2).to_string())
    print('\n=== COVERAGE BY SEASON ===')
    for season, group in m.groupby('season'):
        p = group[group['minsPlayed'].gt(0)]
        print(f'{season}: rows={len(group):,}, matches={group.match_id.nunique()}, '
              f'played_rows={len(p):,}, played_matches={p.match_id.nunique()}, '
              f'pass_null_played={p.totalPass.isna().mean()*100:.1f}%, '
              f'duelWon_null_played={p.duelWon.isna().mean()*100:.1f}%, '
              f'progressiveCarries_null_played={p.progressiveCarries.isna().mean()*100:.1f}%')
    print('\n=== POSITION-SPECIFIC COVERAGE (POSITIVE MINUTES) ===')
    for pos, group in m.loc[played].groupby('position', dropna=False):
        print(f'{pos}: rows={len(group):,}, saves_null={group.saves.isna().mean()*100:.1f}%, '
              f'totalPass_null={group.totalPass.isna().mean()*100:.1f}%')

    print('\n=== PLAYER PROFILE COVERAGE ===')
    ids = m['player_id'].dropna().unique()
    print('Distinct EPL player IDs (includes 2016/17):', len(ids))
    profiles = profiles.copy()
    profiles['dob_parsed'] = parse_dates(profiles['dob'])
    print('Profile rows matching EPL IDs:', len(profiles))
    print('Repeated profile IDs:', int(profiles['player_id'].duplicated().sum()))
    print('EPL IDs found in profiles:', profiles.player_id.nunique())
    print('EPL IDs with a parseable DOB:', profiles.loc[profiles.dob_parsed.notna(), 'player_id'].nunique())
    conflicts = profiles.groupby('player_id')['dob_parsed'].nunique().gt(1).sum()
    print('Profile IDs with conflicting DOBs:', int(conflicts))
    for col in ['player_name','first_name','last_name','nationality','height_cm']:
        v = profiles[col]
        valid = v.notna() & v.astype('string').str.strip().ne('').fillna(False)
        print(f'IDs with {col}:', profiles.loc[valid,'player_id'].nunique())
    print('\nSample profile records:')
    print(profiles[['player_id','player_name','first_name','last_name','dob','dob_source']].head(8).to_string(index=False))


def main():
    stats_cols = ['competition','season','match_id','match_date','player_id','team_id','position','team_position'] + METRICS
    filters = {'competition':['EPL'], 'season':SEASONS}
    print('Reading EPL player rows only, including 2016/17 lookback...', flush=True)
    parts = list(select_batches(OPTA/'opta_player_stats.parquet', stats_cols, filters))
    if not parts:
        raise SystemExit('No EPL records found for selected seasons.')
    m = pd.concat(parts, ignore_index=True)
    del parts
    print(f'Retained {len(m):,} rows and {len(m.columns)} columns.', flush=True)
    print('Reading EPL fixtures...', flush=True)
    parts = list(select_batches(OPTA/'opta_fixtures.parquet', ['competition','season','match_id','match_date'], filters))
    fixtures = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['match_id','match_date'])
    del parts
    print('Reading player profiles...', flush=True)
    profile_cols = ['player_id','player_name','first_name','last_name','dob','dob_source','nationality','height_cm']
    ids = m.player_id.dropna().unique().tolist()
    parts = list(select_batches(OPTA/'opta_players.parquet', profile_cols, {'player_id':ids}))
    profiles = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=profile_cols)
    del parts
    summarize_matches(m, fixtures, profiles)
    print('\nAudit complete. No data files changed.')


if __name__ == '__main__':
    main()
