"""TransferIQ V2F: audit historical competition and achievement evidence.
Run: python src/inspect_achievement_data.py
Reads only local CSVs, writes audit reports; no features or models changed.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = pd.Timestamp('2024-07-01')  # development period only
CHUNK = 100_000


def dates(s):
    return pd.to_datetime(s, errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()


def read_selected(path, required, optional=()):
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    print(f'{path.name}: {", ".join(columns)}')
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(f'{path.name}: missing required fields {sorted(missing)}')
    return pd.read_csv(path, usecols=[c for c in (*required, *optional) if c in columns], dtype='string')


def audit(root=ROOT):
    raw = root/'data'/'raw'
    out = root/'results'/'market_value_v2'/'achievement_audit'
    out.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(root/'data'/'processed'/'pl_market_value_enriched.csv', usecols=['player_id','valuation_date','season_start','split'], dtype={'player_id':'string'})
    base = base.loc[base.split.isin(['train','validation']) & base.season_start.le(2023)].copy()
    base['valuation_date'] = dates(base.valuation_date)
    if base.empty or base.valuation_date.isna().any() or base.valuation_date.ge(CUTOFF).any():
        raise ValueError('Invalid development dates')
    ids = set(base.player_id.dropna())
    print(f'Development players: {len(ids):,}; valuations: {len(base):,}')
    comp = read_selected(raw/'competitions.csv', ['competition_id'], ['name','competition_name','type','sub_type','country_name','domestic_league_code','competition_code','confederation'])
    if comp.competition_id.isna().any() or comp.competition_id.duplicated().any():
        raise ValueError('Competition IDs missing or duplicated')
    games = read_selected(raw/'games.csv', ['game_id','competition_id','season','date','home_club_id','away_club_id'], ['round','home_club_goals','away_club_goals','home_club_name','away_club_name','competition_type','aggregate'])
    games['date'] = dates(games.date)
    print(f'Games with missing/invalid dates: {games.date.isna().sum():,}')
    games = games.loc[games.date.lt(CUTOFF)].copy()
    before = len(games)
    games = games.drop_duplicates()
    conflicts = games.game_id.duplicated(keep=False) | games.game_id.isna()
    print(f'Exact duplicate game rows: {before-len(games):,}; rows with conflicting/missing game ID: {conflicts.sum():,}')
    games.loc[conflicts].to_csv(out/'game_conflicts.csv', index=False)
    games = games.loc[~conflicts].copy()
    print(f'Dated games before cutoff: {len(games):,}; earliest: {games.date.min()}')
    # Report all competition labels; never infer senior international status from nationality.
    counts = games.groupby('competition_id',dropna=False).agg(games=('game_id','size'),first_game=('date','min'),last_game=('date','max')).reset_index()
    cols = ['player_id','game_id','date','competition_id','player_club_id','minutes_played','goals','assists']
    header = pd.read_csv(raw/'appearances.csv',nrows=0).columns.tolist()
    print('appearances.csv:', ', '.join(header))
    if not set(cols).issubset(header):
        raise ValueError(f'Appearance fields missing: {sorted(set(cols)-set(header))}')
    pieces=[]
    for a in pd.read_csv(raw/'appearances.csv', usecols=cols, dtype='string', chunksize=CHUNK):
        a = a.loc[a.player_id.isin(ids)].copy()
        a['date'] = dates(a.date)
        a = a.loc[a.date.lt(CUTOFF)]
        for c in ('minutes_played','goals','assists'):
            a[c] = pd.to_numeric(a[c],errors='coerce')
        pieces.append(a)
    a = pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame(columns=cols)
    print(f'Target-player dated appearances before cutoff: {len(a):,}; unknown minutes: {a.minutes_played.isna().sum():,}')
    before = len(a)
    a = a.drop_duplicates()
    conflicts = a.duplicated(['player_id','game_id'],keep=False) | a.game_id.isna()
    print(f'Exact duplicate appearance rows: {before-len(a):,}; conflicting/missing key rows: {conflicts.sum():,}')
    a.loc[conflicts].to_csv(out/'appearance_conflicts.csv',index=False)
    a = a.loc[~conflicts & a.minutes_played.gt(0) & np.isfinite(a.minutes_played)].copy()
    z = a.merge(games[['game_id','date','competition_id','season','home_club_id','away_club_id']],on='game_id',how='left',suffixes=('','_game'),indicator=True,validate='many_to_one')
    valid = (z._merge.eq('both') & z.date.eq(z.date_game) & z.competition_id.eq(z.competition_id_game) & (z.player_club_id.eq(z.home_club_id)|z.player_club_id.eq(z.away_club_id))).fillna(False)
    print(f'Positive-minute rows: {len(z):,}; game/date/competition/team verified: {valid.sum():,}; rejected: {(~valid).sum():,}')
    z.loc[~valid].to_csv(out/'appearance_alignment_rejections.csv',index=False)
    z=z.loc[valid].copy()
    agg=z.groupby('competition_id',dropna=False).agg(target_appearances=('game_id','size'),target_players=('player_id','nunique'),missing_goals=('goals',lambda s:s.isna().sum()),missing_assists=('assists',lambda s:s.isna().sum())).reset_index()
    report=counts.merge(comp,on='competition_id',how='left',validate='one_to_one').merge(agg,on='competition_id',how='left',validate='one_to_one')
    for c in ('target_appearances','target_players','missing_goals','missing_assists'):
        report[c]=report[c].fillna(0).astype(int)
    report=report.sort_values(['target_appearances','competition_id'],ascending=[False,True])
    report.to_csv(out/'competition_coverage.csv',index=False)
    show=[c for c in ['competition_id','name','competition_name','type','sub_type','games','target_appearances','target_players'] if c in report]
    print('\n=== COMPETITION COVERAGE (DEVELOPMENT PLAYERS) ===')
    print(report[show].to_string(index=False))
    season_games=games.groupby(['competition_id','season'],dropna=False).agg(games=('game_id','size'),first_game=('date','min'),last_game=('date','max')).reset_index()
    season_apps=z.groupby(['competition_id','season'],dropna=False).agg(target_appearances=('game_id','size'),target_players=('player_id','nunique')).reset_index()
    season_report=season_games.merge(season_apps,on=['competition_id','season'],how='left').merge(comp,on='competition_id',how='left')
    for c in ('target_appearances','target_players'): season_report[c]=season_report[c].fillna(0).astype(int)
    season_report.to_csv(out/'competition_season_coverage.csv',index=False)
    if 'round' in games:
        r=games.groupby(['competition_id','round'],dropna=False).size().rename('games').reset_index()
        r.to_csv(out/'competition_round_labels.csv',index=False)
        # Only literal final labels, not semifinal or quarterfinal. These are candidates,
        # not verified trophy outcomes (penalties, two legs, replay and aggregate matter).
        f=games.loc[games['round'].str.strip().str.casefold().isin(['final','finals','finale'])].copy()
        f.to_csv(out/'final_round_candidates.csv',index=False)
        print('\n=== LITERAL FINAL-ROUND CANDIDATES (NOT VERIFIED TITLES) ===')
        print(f.groupby('competition_id').size().rename('games').to_string())
    else:
        print('No round field; final-round candidate audit unavailable.')
    for file in ('national_teams.csv','countries.csv'):
        p=raw/file
        if p.exists(): print(f'{file} fields:', ', '.join(pd.read_csv(p,nrows=0).columns))
        else: print(f'{file}: not present')
    print(f'\nReports: {out}')
    print('Historical competition coverage only. No lifetime caps or trophies inferred; no training performed.')
    return report


if __name__=='__main__':
    audit()
