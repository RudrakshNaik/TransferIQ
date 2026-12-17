"""Read-only schema and coverage audit for the archived Understat data."""
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'supplementary' / 'understat'
BATCH_SIZE = 32768
FILES = ['understat_roster.parquet', 'understat_metadata.parquet']


def choose(columns, *options):
    return next((c for c in options if c in columns), None)


def inspect(path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    columns = pf.schema_arrow.names
    print(f'\n=== {path.name} ===')
    print(f'Rows: {pf.metadata.num_rows:,}; columns: {len(columns)}')
    print(pf.schema_arrow)
    league = choose(columns, 'league_code', 'league', 'competition')
    season = choose(columns, 'season_input', 'season', 'season_id')
    date = choose(columns, 'match_date', 'date', 'datetime')
    match = choose(columns, 'match_id', 'understat_id', 'game_id', 'fixture_id')
    player = choose(columns, 'player_id')
    minutes = choose(columns, 'time', 'minutes', 'mins_played')
    xg = choose(columns, 'x_g', 'xg', 'xG')
    xa = choose(columns, 'x_a', 'xa', 'xA')
    print('Detected fields:', dict(league=league, season=season, date=date,
                                   match=match, player=player, minutes=minutes, xg=xg, xa=xa))
    print('Sample rows (first 3, all columns):')
    first = next(pf.iter_batches(batch_size=3), None)
    if first is not None:
        print(first.to_pandas().to_string(index=False))
    if not league:
        print('No recognised league column. Inspect schema before filtering.')
        return
    selected = list(dict.fromkeys(c for c in [league, season, date, match, player, minutes, xg, xa] if c))
    leagues, seasons, missing = Counter(), Counter(), Counter()
    match_ids, player_ids, pairs = set(), set(), set()
    rows = positive = duplicate_pairs = 0
    earliest = latest = None
    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=selected):
        df = batch.to_pandas()
        labels = df[league].astype('string').str.strip().str.lower()
        leagues.update(labels.fillna('<missing>').tolist())
        epl = df.loc[labels.isin(['epl','eng','premier league','english premier league','eng-premier league'])]
        rows += len(epl)
        if season:
            seasons.update(epl[season].astype('string').fillna('<missing>').tolist())
        if date:
            # Parse individual date prefixes to avoid mixed-format inference.
            d = pd.to_datetime(epl[date].astype('string').str.slice(0,10), format='%Y-%m-%d', errors='coerce')
            missing['invalid_or_missing_date'] += int(d.isna().sum())
            if d.notna().any():
                earliest = d.min() if earliest is None else min(earliest, d.min())
                latest = d.max() if latest is None else max(latest, d.max())
        if match:
            match_ids.update(epl[match].dropna().astype(str))
        if player:
            player_ids.update(epl[player].dropna().astype(str))
        if match and player:
            for pair in epl[[match,player]].dropna().astype(str).itertuples(index=False,name=None):
                duplicate_pairs += pair in pairs
                pairs.add(pair)
        if minutes:
            playing = epl.loc[pd.to_numeric(epl[minutes], errors='coerce').gt(0)]
            positive += len(playing)
            for field in [xg, xa]:
                if field:
                    values = pd.to_numeric(playing[field], errors='coerce')
                    missing[f'{field}_missing_or_nonnumeric'] += int(values.isna().sum())
                    missing[f'{field}_negative'] += int(values.lt(0).sum())
                    missing[f'{field}_zero'] += int(values.eq(0).sum())
    print('League counts:', dict(leagues))
    print('EPL rows:', rows)
    print('EPL season counts:', dict(sorted(seasons.items())))
    if date: print('EPL date range:', earliest, 'to', latest)
    if match: print('Distinct EPL match IDs:', len(match_ids))
    if player: print('Distinct EPL player IDs:', len(player_ids))
    if match and player: print('Repeated player-match keys:', duplicate_pairs)
    if minutes: print('Positive-minute EPL rows:', positive)
    print('Quality counts:', dict(missing))
    if not rows: print('No EPL rows recognised; check printed league labels.')


if __name__ == '__main__':
    for filename in FILES:
        path = DATA / filename
        if not path.is_file():
            raise SystemExit(f'Missing file: {path}')
        inspect(path)
    print('\nRead-only audit complete. No datasets or models changed.')
