"""TransferIQ Phase 5: inspect Opta Parquet files without modifying them.

Run from the project root: python src/inspect_opta_data.py
If the league cannot be selected automatically, pass --competition "EXACT LABEL".
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import re

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OPTA = ROOT / 'data' / 'supplementary' / 'opta'
STATS = [
    'minsPlayed', 'goals', 'goalAssist', 'totalPass', 'accuratePass',
    'totalLongBalls', 'accurateLongBalls', 'duelWon', 'duelLost',
    'aerialWon', 'aerialLost', 'totalTackle', 'wonTackle', 'interception',
    'totalClearance', 'outfielderBlock', 'ballRecovery', 'totalScoringAtt',
    'ontargetScoringAtt', 'bigChanceCreated', 'bigChanceMissed',
    'wonContest', 'totalContest', 'progressiveCarries', 'touches',
    'saves', 'cleanSheet', 'goalsConceded', 'errorLeadToGoal',
]
IDS = ['competition', 'season', 'match_id', 'match_date', 'player_id',
       'player_name', 'team_id', 'team_name', 'dob_raw', 'position']
BATCH = 65_536


def normalise(value):
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', value.lower()).split())


def choose_league(labels):
    # Do not automatically select other countries' Premier Leagues.
    preferred = {'english premier league', 'england premier league',
                 'premier league england', 'epl', 'premier league english'}
    exact = [x for x in labels if normalise(x) in preferred]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return None
    plain = [x for x in labels if normalise(x) == 'premier league']
    return plain[0] if len(plain) == 1 else None


def metadata(path):
    if not path.is_file():
        print(f'NOT FOUND: {path.name}')
        return None
    f = pq.ParquetFile(path)
    print(f'{path.name}: {f.metadata.num_rows:,} rows, '
          f'{len(f.schema_arrow.names)} columns')
    return f


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--competition', help='Exact competition label to inspect')
    args = parser.parse_args()
    print('=== OPTA FILES ===')
    stats = metadata(OPTA / 'opta_player_stats.parquet')
    for name in ('opta_fixtures.parquet', 'opta_players.parquet'):
        f = metadata(OPTA / name)
        if f is not None:
            print('Columns:', ', '.join(f.schema_arrow.names))
    if stats is None:
        return
    available = set(stats.schema_arrow.names)
    required = {'competition', 'season', 'match_id', 'match_date',
                'player_id', 'team_id', 'team_name'}
    if not required <= available:
        print('Required fields missing:', sorted(required - available))
        return

    print('\n=== COMPETITION LABELS ===', flush=True)
    competitions = Counter()
    for batch in stats.iter_batches(columns=['competition'], batch_size=BATCH):
        competitions.update(str(x) for x in batch.column(0).to_pylist() if x is not None)
    for label, n in competitions.most_common():
        print(f'{label}: {n:,}')
    league = args.competition or choose_league(competitions)
    if league not in competitions:
        print('\nNo unambiguous league selected. Run again with --competition "EXACT LABEL"')
        return
    print(f'\n=== SELECTED COMPETITION: {league} ===', flush=True)
    print('Check the team names below to confirm this is the English Premier League.')

    cols = [c for c in IDS + STATS if c in available]
    metrics = [c for c in STATS if c in available]
    print('Requested stats absent from schema:', sorted(set(STATS) - available))
    season_rows = Counter()
    matches, teams, players = defaultdict(set), defaultdict(set), defaultdict(set)
    season_missing = defaultdict(Counter)
    missing, invalid, zero, nonzero = Counter(), Counter(), Counter(), Counter()
    all_teams = set()
    keys = set()
    duplicates = missing_keys = bad_dates = total = 0
    first_date = last_date = None
    samples = []
    for batch in stats.iter_batches(columns=cols, batch_size=BATCH):
        idx = batch.schema.get_field_index('competition')
        mask = pc.equal(batch.column(idx), league)
        frame = batch.filter(mask).to_pandas()
        if frame.empty:
            continue
        total += len(frame)
        if len(samples) < 8:
            samples.extend(frame[[c for c in ('player_id', 'player_name', 'dob_raw',
                            'team_name', 'match_date', 'season') if c in frame]].head(8-len(samples)).to_dict('records'))
        dates = pd.to_datetime(frame['match_date'], errors='coerce', utc=True, format='mixed')
        bad_dates += int(dates.isna().sum())
        if dates.notna().any():
            a, b = dates.min(), dates.max()
            first_date = a if first_date is None else min(first_date, a)
            last_date = b if last_date is None else max(last_date, b)
        all_teams.update(frame['team_name'].dropna().astype(str))
        keycols = ['match_id', 'player_id', 'team_id']
        valid = frame[keycols].notna().all(axis=1)
        missing_keys += int((~valid).sum())
        for key in frame.loc[valid, keycols].itertuples(index=False, name=None):
            if key in keys:
                duplicates += 1
            keys.add(key)
        # Preserve nulls: an unrecorded metric is not automatically a zero.
        for c in metrics:
            raw = frame[c]
            numeric = pd.to_numeric(raw, errors='coerce')
            missing[c] += int(raw.isna().sum())
            invalid[c] += int((raw.notna() & numeric.isna()).sum())
            zero[c] += int(numeric.eq(0).sum())
            nonzero[c] += int((numeric.notna() & numeric.ne(0)).sum())
        for c in ['player_name', 'dob_raw', 'position']:
            if c in frame:
                missing[c] += int(frame[c].isna().sum())
        for season, group in frame.groupby('season', dropna=False):
            label = str(season)
            season_rows[label] += len(group)
            matches[label].update(group['match_id'].dropna())
            teams[label].update(group['team_id'].dropna())
            players[label].update(group['player_id'].dropna())
            for c in ['totalPass', 'duelWon', 'totalTackle', 'saves', 'progressiveCarries']:
                if c in group:
                    season_missing[label][c] += int(group[c].isna().sum())
    if not total:
        print('No matching rows.'); return
    print(f'Player-match rows: {total:,}')
    print(f'Date range: {first_date} to {last_date}')
    print(f'Unparseable or missing dates: {bad_dates:,}')
    print(f'Missing match/player/team key: {missing_keys:,}')
    print(f'Repeated match/player/team keys: {duplicates:,}')
    print('Teams (sample):', ', '.join(sorted(all_teams)[:25]))
    print('\n=== COVERAGE BY SEASON ===')
    print(f'{"Season":<20} {"Rows":>10} {"Matches":>9} {"Teams":>7} {"Players":>9}')
    for s in sorted(season_rows):
        print(f'{s:<20} {season_rows[s]:>10,} {len(matches[s]):>9,} {len(teams[s]):>7,} {len(players[s]):>9,}')
    print('\n=== STAT FIELD COVERAGE (ALL SELECTED SEASONS) ===')
    print(f'{"Field":<25} {"Null %":>9} {"Invalid":>10} {"Zero":>12} {"Nonzero":>12}')
    for c in metrics:
        print(f'{c:<25} {100*missing[c]/total:>8.2f}% {invalid[c]:>10,} {zero[c]:>12,} {nonzero[c]:>12,}')
    print('\n=== NULL PERCENTAGES BY SEASON (SELECTED STATS) ===')
    for s in sorted(season_rows):
        values = ', '.join(f'{c}={100*n/season_rows[s]:.1f}%' for c, n in season_missing[s].items())
        print(f'{s}: {values}')
    print('\n=== IDENTITY FIELD NULL PERCENTAGES ===')
    for c in ['player_name', 'dob_raw', 'position']:
        if c in available:
            print(f'{c}: {100*missing[c]/total:.2f}%')
    print('\n=== SAMPLE IDENTITIES ===')
    print(pd.DataFrame(samples).to_string(index=False))
    print('\nInspection complete. No data files changed.')


if __name__ == '__main__':
    main()
