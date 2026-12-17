"""TransferIQ V2D/E: clean Understat and align EPL fixtures and player identities.
Run from project root: python src/understat_alignment.py
No model training; raw files and V1/V2 outputs are unchanged. Identity resolution
is retrospective and does not independently establish a player's identity.
"""
from pathlib import Path
from collections import Counter, defaultdict
import re
import unicodedata
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
DATA = ROOT / 'data' / 'supplementary' / 'understat'
OUT = ROOT / 'results' / 'understat'
PROCESSED = ROOT / 'data' / 'processed'
META = ['understat_id','match_date','home_team','away_team','home_team_id','away_team_id',
        'home_score','away_score','home_xg','away_xg','league_code','season','season_input']
ROSTER = ['understat_id','player_id','player','team_id','time','goals','assists','shots',
          'x_g','x_a','x_g_chain','x_g_buildup','key_passes','position','league_code','season_input']
EVENTS = ['time','goals','assists','shots','x_g','x_a','x_g_chain','x_g_buildup','key_passes']


def norm(v):
    if pd.isna(v): return ''
    s = str(v).casefold().translate(str.maketrans({'ł':'l','ø':'o','đ':'d','ð':'d','æ':'ae','œ':'oe','þ':'th'}))
    return ' '.join(re.findall(r'[a-z0-9]+',''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))))


# Explicit spelling variants, not fuzzy guessing. Unrecognised names stay unmatched.
CLUBS = {
    'arsenal':['arsenal'], 'aston villa':['aston villa'], 'bournemouth':['bournemouth','afc bournemouth'],
    'brighton':['brighton','brighton and hove albion','brighton hove albion'],
    'burnley':['burnley'], 'brentford':['brentford'], 'cardiff':['cardiff','cardiff city'],
    'chelsea':['chelsea'], 'crystal palace':['crystal palace'], 'everton':['everton'],
    'fulham':['fulham'], 'huddersfield':['huddersfield','huddersfield town'],
    'hull':['hull','hull city'], 'ipswich':['ipswich','ipswich town'],
    'leeds':['leeds','leeds united'], 'leicester':['leicester','leicester city'],
    'liverpool':['liverpool'], 'man city':['manchester city','man city'],
    'man united':['manchester united','man united','man utd'],
    'middlesbrough':['middlesbrough'], 'newcastle':['newcastle','newcastle united'],
    'norwich':['norwich','norwich city'], 'nottingham forest':['nottingham forest','nottm forest','nottingham'],
    'sheffield united':['sheffield united','sheff utd'], 'southampton':['southampton'],
    'stoke':['stoke','stoke city'], 'sunderland':['sunderland'], 'swansea':['swansea','swansea city'],
    'tottenham':['tottenham','tottenham hotspur','spurs'], 'watford':['watford'],
    'west brom':['west brom','west bromwich albion','west bromwich'],
    'west ham':['west ham','west ham united'], 'wolves':['wolves','wolverhampton wanderers','wolverhampton'],
    'qpr':['queens park rangers','qpr'],
}
CLUB_ALIAS = {v:k for k,vs in CLUBS.items() for v in vs}


def club(v):
    n=norm(v)
    n=re.sub(r'^(fc|afc) ', '', n)
    n=re.sub(r' (fc|afc)$', '', n)
    return CLUB_ALIAS.get(n,n)


def dates(s):
    return pd.to_datetime(s.astype('string').str[:10], format='%Y-%m-%d', errors='coerce')


def read_epl(path, cols):
    import pyarrow.parquet as pq
    parts=[]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32768,columns=cols):
        d=batch.to_pandas()
        d=d[d.league_code.astype('string').str.lower().eq('eng')]
        if len(d): parts.append(d)
    if not parts: raise ValueError(f'No EPL rows: {path}')
    return pd.concat(parts,ignore_index=True)


def deduplicate(frame, keys, relevant):
    """Drop repeated identical payloads; exclude every conflicting key."""
    d=frame.copy()
    missing=d[keys].isna().any(axis=1)
    invalid=d[missing].copy(); d=d[~missing].copy()
    distinct=d.drop_duplicates(keys+relevant)
    conflicts=distinct[distinct.duplicated(keys,keep=False)].copy()
    clean=distinct[~distinct.duplicated(keys,keep=False)].copy()
    return clean, conflicts, invalid, len(d)-len(distinct)


def clean_understat(meta, roster):
    m=meta.copy(); r=roster.copy()
    m['date']=dates(m.match_date)
    # Ignore archive-ingestion season labels when comparing duplicate payloads.
    # Canonical season comes from the matched Transfermarkt fixture.
    for k in ('home_score','away_score','home_xg','away_xg'):
        m[k]=pd.to_numeric(m[k],errors='coerce')
    for k in EVENTS: r[k]=pd.to_numeric(r[k],errors='coerce')
    m['home_key']=m.home_team.map(club); m['away_key']=m.away_team.map(club)
    m, mc, mi, md=deduplicate(m,['understat_id'],['date','home_key','away_key','home_team_id','away_team_id','home_score','away_score','home_xg','away_xg'])
    r, rc, ri, rd=deduplicate(r,['understat_id','player_id'],['player','team_id','position',*EVENTS])
    badm=m[['date','home_team_id','away_team_id','home_score','away_score']].isna().any(axis=1)|m.home_key.eq('')|m.away_key.eq('')|m.home_team_id.eq(m.away_team_id)|m.home_score.lt(0)|m.away_score.lt(0)
    badr=r[EVENTS].isna().any(axis=1)|~np.isfinite(r[EVENTS]).all(axis=1)|r[EVENTS].lt(0).any(axis=1)|r.time.le(0)|r.team_id.isna()|r.player.map(norm).eq('')
    audit={'metadata_duplicate_rows_removed':md,'metadata_conflicting_ids':mc.understat_id.nunique(),
           'metadata_missing_key_rows':len(mi),'metadata_invalid_payload_rows':int(badm.sum()),
           'roster_duplicate_rows_removed':rd,'roster_conflicting_keys':len(rc[['understat_id','player_id']].drop_duplicates()),
           'roster_missing_key_rows':len(ri),'roster_invalid_payload_rows':int(badr.sum())}
    return m[~badm].copy(),r[~badr].copy(),audit,{'metadata_conflicts':mc,'roster_conflicts':rc,'metadata_invalid':pd.concat([mi,m[badm]]),'roster_invalid':pd.concat([ri,r[badr]])}


def align_fixtures(meta, games, clubs):
    g=games.copy()
    if g.game_id.duplicated().any(): raise ValueError('Duplicate Transfermarkt fixture IDs')
    if clubs.club_id.duplicated().any(): raise ValueError('Duplicate club IDs')
    names=clubs.set_index('club_id').name.map(club)
    g['home_key']=g.home_club_id.map(names); g['away_key']=g.away_club_id.map(names)
    g['date']=dates(g.date)
    for k in ('home_club_goals','away_club_goals'):
        g[k]=pd.to_numeric(g[k],errors='coerce')
    g=g.rename(columns={'home_club_goals':'home_score','away_club_goals':'away_score','season':'season_start'})
    keys=['date','home_key','away_key','home_score','away_score']
    g=g.dropna(subset=keys)
    # Avoid ambiguous matches in either provider, even with exact keys.
    g=g[~g.duplicated(keys,keep=False)]
    m=meta[~meta.duplicated(keys,keep=False)]
    f=m.merge(g[['game_id','home_club_id','away_club_id','season_start',*keys]],on=keys,validate='one_to_one')
    return f


def attach_roster(roster, fixtures):
    f=fixtures[['understat_id','game_id','date','season_start','home_team_id','away_team_id','home_club_id','away_club_id']]
    r=roster.merge(f,on='understat_id',validate='many_to_one')
    home=r.team_id.eq(r.home_team_id); away=r.team_id.eq(r.away_team_id)
    good=home ^ away
    r['club_id']=r.home_club_id.where(home,r.away_club_id)
    return r[good].copy(),r[~good].copy()


def compatible(a,b):
    # Strong full-name / multi-token subset only; single-name mononyms may match exactly.
    if a==b and a: return True
    x,y=set(a.split()),set(b.split())
    return min(len(x),len(y))>=2 and (x<=y or y<=x)


def resolve_players(tm, us, profiles, target_ids):
    # tm and us restricted to shared fixtures, with valid club assignment.
    # Count shared fixture AND team, not just common match dates.
    tgroups={k:g for k,g in tm.groupby('player_id')}
    ugroups={k:g for k,g in us.groupby('player_id')}
    ukeys={k:set(zip(g.game_id,g.club_id)) for k,g in ugroups.items()}
    unames={k:{norm(x) for x in g.player if norm(x)} for k,g in ugroups.items()}
    by_fixture=defaultdict(set)
    for uid, ks in ukeys.items():
        for key in ks: by_fixture[key].add(uid)
    prof=profiles.set_index('player_id')
    candidates=[]; decisions=[]
    for tid in sorted(target_ids):
        name=prof.loc[tid,'name'] if tid in prof.index else ''
        full=''
        if tid in prof.index:
            row=prof.loc[tid]
            full=' '.join(str(row[c]) for c in ('first_name','last_name') if pd.notna(row[c]))
        tn={norm(name),norm(full)}-{''}
        t=tgroups.get(tid)
        tk=set(zip(t.game_id,t.club_id)) if t is not None else set()
        possible=set().union(*(by_fixture[k] for k in tk)) if tk else set()
        rows=[]
        for uid in sorted(possible):
            if not any(compatible(a,b) for a in tn for b in unames[uid]): continue
            uk=ukeys[uid]; shared=len(tk&uk)
            # Denominators restricted to matches in both archives; missing appearances penalise overlap.
            overlap=shared/len(tk|uk)
            same_fixture_conflict=len({x[0] for x in tk}&{x[0] for x in uk})-shared
            pair=t.merge(ugroups[uid],on=['game_id','club_id'],suffixes=('_tm','_us'),validate='one_to_one')
            valid=pair.goals_tm.notna() & pair.goals_us.notna()
            agreement=float(pair.loc[valid,'goals_tm'].eq(pair.loc[valid,'goals_us']).mean()) if valid.any() else np.nan
            eligible=shared>=3 and overlap>=.60 and same_fixture_conflict==0 and valid.sum()>=3 and agreement>=.90
            rows.append(dict(transfermarkt_id=tid,transfermarkt_name=name,understat_id=uid,
                             understat_name=' / '.join(sorted(ugroups[uid].player.astype(str).unique())),
                             shared_fixture_team=shared,jaccard_overlap=overlap,conflicting_team_fixtures=same_fixture_conflict,
                             goal_agreement=agreement,eligible=bool(eligible)))
        candidates.extend(rows)
        eligible=[r for r in rows if r['eligible']]
        if len(eligible)==1: decisions.append({**eligible[0],'status':'proposed'})
        else: decisions.append(dict(transfermarkt_id=tid,transfermarkt_name=name,understat_id='',status='ambiguous' if len(eligible)>1 else 'review' if rows else 'no_candidate'))
    counts=Counter(x['understat_id'] for x in decisions if x['status']=='proposed')
    for x in decisions:
        if x['status']=='proposed': x['status']='accepted' if counts[x['understat_id']]==1 else 'id_collision'
    return pd.DataFrame(candidates),pd.DataFrame(decisions)


def read_tm(fixtures, target_ids):
    cols=['player_id','game_id','player_club_id','competition_id','minutes_played','goals','assists']
    parts=[]; ids=set(fixtures.game_id)
    for c in pd.read_csv(RAW/'appearances.csv',usecols=cols,dtype={k:'string' for k in ['player_id','game_id','player_club_id']},chunksize=50000):
        c=c[c.competition_id.eq('GB1')&c.player_id.isin(target_ids)&c.game_id.isin(ids)].copy()
        for k in ['minutes_played','goals','assists']: c[k]=pd.to_numeric(c[k],errors='coerce')
        c=c[c.minutes_played.gt(0)]
        if len(c): parts.append(c)
    if not parts: raise ValueError('No Transfermarkt appearances on shared fixtures')
    t=pd.concat(parts,ignore_index=True).rename(columns={'player_club_id':'club_id'})
    t,conflict,invalid,dups=deduplicate(t,['game_id','player_id'],['club_id','minutes_played','goals','assists'])
    t=t.merge(fixtures[['game_id','home_club_id','away_club_id']],on='game_id',validate='many_to_one')
    valid=t.club_id.eq(t.home_club_id)|t.club_id.eq(t.away_club_id)
    print(f'Transfermarkt duplicate rows removed: {dups}; conflicting rows: {len(conflict)}; invalid keys: {len(invalid)}; invalid club: {(~valid).sum()}')
    return t[valid].copy()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    PROCESSED.mkdir(parents=True,exist_ok=True)
    print('Reading Understat EPL data in batches...',flush=True)
    meta,roster,audit,quarantine=clean_understat(read_epl(DATA/'understat_metadata.parquet',META),read_epl(DATA/'understat_roster.parquet',ROSTER))
    print('\n=== DUPLICATE AND VALIDITY AUDIT ===')
    for k,v in audit.items(): print(f'{k}: {v:,}')
    pd.DataFrame([audit]).to_csv(OUT/'cleaning_audit.csv',index=False)
    for name,frame in quarantine.items(): frame.to_csv(OUT/f'{name}.csv',index=False)
    gcols=['game_id','competition_id','season','date','home_club_id','away_club_id','home_club_goals','away_club_goals']
    games=pd.read_csv(RAW/'games.csv',usecols=gcols,dtype={k:'string' for k in ['game_id','home_club_id','away_club_id']})
    games['season']=pd.to_numeric(games.season,errors='coerce')
    games=games[games.competition_id.eq('GB1')&games.season.between(2016,2025)].copy()
    clubs=pd.read_csv(RAW/'clubs.csv',usecols=['club_id','name'],dtype={'club_id':'string'})
    f=align_fixtures(meta,games,clubs)
    if f.empty: raise ValueError('No fixture matches; inspect team aliases and dates')
    f.to_csv(OUT/'fixture_mapping.csv',index=False)
    meta[~meta.understat_id.isin(f.understat_id)].to_csv(OUT/'unmatched_understat_metadata.csv',index=False)
    games[~games.game_id.isin(f.game_id)].to_csv(OUT/'unmatched_transfermarkt_fixtures.csv',index=False)
    season=games.groupby('season').game_id.nunique().rename('tm_fixtures').to_frame().join(f.groupby('season_start').game_id.nunique().rename('aligned_fixtures')).fillna(0)
    season['coverage']=season.aligned_fixtures/season.tm_fixtures
    season.to_csv(OUT/'fixture_coverage.csv')
    print('\n=== FIXTURE COVERAGE ===\n'+season.to_string())
    us,invalid=attach_roster(roster,f)
    invalid.to_csv(OUT/'roster_invalid_team.csv',index=False)
    print(f'Aligned Understat player-match rows: {len(us):,}; invalid team rows: {len(invalid):,}',flush=True)
    base=pd.read_csv(PROCESSED/'pl_market_value.csv',usecols=['player_id','split'],dtype={'player_id':'string'})
    targets=set(base.player_id.dropna())
    profiles=pd.read_csv(RAW/'players.csv',usecols=['player_id','name','first_name','last_name'],dtype={'player_id':'string'})
    profiles=profiles[profiles.player_id.isin(targets)]
    if profiles.player_id.duplicated().any(): raise ValueError('Duplicate player profiles')
    print('Reading Transfermarkt appearances and resolving player identities...',flush=True)
    tm=read_tm(f,targets)
    candidates,decisions=resolve_players(tm,us,profiles,targets)
    accepted=decisions[decisions.status.eq('accepted')].copy()
    candidates.to_csv(OUT/'player_candidate_evidence.csv',index=False)
    decisions.to_csv(OUT/'player_identity_decisions.csv',index=False)
    decisions[~decisions.status.eq('accepted')].to_csv(OUT/'players_needing_review.csv',index=False)
    print('\n=== PLAYER IDENTITY RESULTS ===\n'+decisions.status.value_counts().to_string())
    if accepted.empty: raise ValueError('No accepted player identities; inspect reports before continuing')
    assert not accepted.transfermarkt_id.duplicated().any() and not accepted.understat_id.duplicated().any()
    accepted.to_csv(PROCESSED/'understat_player_mapping.csv',index=False)
    print(f'Accepted: {len(accepted):,}/{len(targets):,} ({len(accepted)/len(targets):.2%})')
    coverage=base.assign(mapped=base.player_id.isin(accepted.transfermarkt_id)).groupby('split').mapped.agg(['size','sum','mean'])
    print('\n=== VALUATION IDENTITY COVERAGE (not feature coverage) ===\n'+coverage.to_string())
    coverage.to_csv(OUT/'identity_coverage.csv')
    u=us.merge(accepted[['transfermarkt_id','understat_id']].rename(columns={'understat_id':'player_id'}),on='player_id',validate='many_to_one')
    # Keep only exact player + fixture + club matches for subsequent rolling windows.
    p=tm.merge(u,left_on=['player_id','game_id','club_id'],right_on=['transfermarkt_id','game_id','club_id'],suffixes=('_tm','_us'),validate='one_to_one')
    aligned=p[['player_id_tm','player_id_us','understat_id','game_id','club_id','date','season_start','minutes_played','time','goals_tm','goals_us','assists_tm','assists_us','shots','x_g','x_a','x_g_chain','x_g_buildup','key_passes']].rename(columns={'player_id_tm':'player_id','player_id_us':'understat_player_id','understat_id':'understat_match_id'})
    aligned.to_csv(PROCESSED/'understat_aligned_matches.csv',index=False)
    print(f'\nAligned player-match records: {len(aligned):,}')
    print('Training-era event agreement (diagnostic):')
    tr=aligned[aligned.season_start.between(2016,2022)]
    for k in ['goals','assists']:
        a=tr.dropna(subset=[k+'_tm',k+'_us'])
        print(f'{k}: {a[k+"_tm"].eq(a[k+"_us"]).mean():.2%} across {len(a):,} rows')
    print('Saved reports:',OUT)
    print('Saved mapping and aligned matches:',PROCESSED)
    print('No rolling features or model training yet. Existing datasets/models unchanged.')

if __name__=='__main__': main()
