"""TransferIQ Phase 6: conservative retrospective entity resolution.
Run from project root: python src/player_identity_matching.py
Requires audit_opta_quality.py in the same src folder. Raw files are read-only.
"""
from collections import defaultdict, Counter
from pathlib import Path
import re
import unicodedata
import pandas as pd
from audit_opta_quality import select_batches, parse_dates, SEASONS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
OPTA = ROOT / 'data' / 'supplementary' / 'opta'
PROCESSED = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results' / 'identity'


def normalize(value):
    if pd.isna(value):
        return ''
    value = str(value).casefold().translate(str.maketrans({'ł':'l','ø':'o','đ':'d','ð':'d','þ':'th','æ':'ae','œ':'oe'}))
    value = unicodedata.normalize('NFKD', value)
    value = ''.join(c for c in value if not unicodedata.combining(c))
    return ' '.join(re.findall(r'[a-z0-9]+', value))


def aliases(*values):
    return {name for value in values if (name := normalize(value))}


def date_sets(frame, id_col):
    return frame.dropna(subset=['date']).groupby(id_col)['date'].agg(set).to_dict()


def name_match(tm_names, op_names, first, last):
    if tm_names & op_names:
        return 'exact_normalized_name'
    # Handle reordered names, extra middle names and common abbreviated names.
    for a in tm_names:
        for b in op_names:
            x, y = set(a.split()), set(b.split())
            if min(len(x), len(y)) >= 2 and (x <= y or y <= x):
                return 'name_token_subset'
    f, l = normalize(first), normalize(last)
    if f and l:
        initial = f[0]
        for a in tm_names:
            tokens = a.split()
            if len(tokens) >= 2 and a.endswith(' '+l) and tokens[0][0] == initial:
                return 'surname_and_initial'
    return 'none'


def resolve(tm, op, tm_dates, op_dates):
    """Return candidate evidence, accepted matches and review rows; no target values used."""
    by_dob, by_name = defaultdict(set), defaultdict(set)
    opta = {}
    for p in op.itertuples(index=False):
        pid = str(p.player_id)
        full = ' '.join(str(v) for v in (p.first_name, p.last_name) if pd.notna(v))
        names = aliases(p.player_name, full)
        # Some providers reverse names; include an explicit reversed form.
        if pd.notna(p.first_name) and pd.notna(p.last_name):
            names |= aliases(f'{p.last_name} {p.first_name}')
        opta[pid] = (p, names)
        if pd.notna(p.dob_parsed):
            by_dob[p.dob_parsed].add(pid)
        for n in names:
            by_name[n].add(pid)
    candidates, decisions = [], []
    for t in tm.itertuples(index=False):
        tid = str(t.player_id)
        tn = aliases(t.name, t.first_name, t.last_name, t.full_name)
        # A first name or surname alone is too weak for an automatic exact-name match.
        tn_strong = aliases(t.name, t.full_name)
        if pd.notna(t.first_name) and pd.notna(t.last_name):
            tn_strong |= aliases(f'{t.first_name} {t.last_name}')
        ids = set(by_dob.get(t.dob_parsed, set())) if pd.notna(t.dob_parsed) else set()
        for n in tn_strong:
            ids |= by_name.get(n, set())
        rows = []
        for oid in ids:
            p, on = opta[oid]
            dob_ok = bool(pd.notna(t.dob_parsed) and pd.notna(p.dob_parsed) and t.dob_parsed == p.dob_parsed)
            shared = len(tm_dates.get(tid, set()) & op_dates.get(oid, set()))
            nm = name_match(tn_strong, on, p.first_name, p.last_name)
            if not dob_ok and nm == 'none':
                continue
            # Even an exact DOB/name requires match-history corroboration.
            eligible = dob_ok and nm != 'none' and shared >= 2
            rows.append(dict(transfermarkt_id=tid, transfermarkt_name=t.name,
                             transfermarkt_dob=t.dob_parsed, opta_id=oid,
                             opta_name=p.player_name, opta_first_name=p.first_name,
                             opta_last_name=p.last_name, opta_dob=p.dob_parsed,
                             dob_match=dob_ok, name_match=nm, shared_match_dates=shared,
                             eligible=eligible))
        rows.sort(key=lambda r: (r['eligible'], r['dob_match'], r['name_match'] != 'none', r['shared_match_dates']), reverse=True)
        candidates.extend(rows)
        qualified = [r for r in rows if r['eligible']]
        if len(qualified) == 1:
            decisions.append({**qualified[0], 'status':'proposed'})
        else:
            decisions.append(dict(transfermarkt_id=tid, transfermarkt_name=t.name,
                                  transfermarkt_dob=t.dob_parsed, opta_id='',
                                  status='ambiguous' if len(qualified)>1 else ('review' if rows else 'no_candidate')))
    counts = Counter(r['opta_id'] for r in decisions if r['status']=='proposed')
    for r in decisions:
        if r['status']=='proposed':
            r['status'] = 'accepted' if counts[r['opta_id']]==1 else 'opta_id_collision'
    return pd.DataFrame(candidates), pd.DataFrame(decisions)


def main():
    base = pd.read_csv(PROCESSED/'pl_market_value.csv', usecols=['player_id','split'], dtype={'player_id':'string'})
    target_ids = set(base.player_id.dropna())
    print(f'Transfermarkt target player IDs: {len(target_ids):,}', flush=True)
    required = ['player_id','name','date_of_birth']
    optional = ['first_name','last_name']
    header = pd.read_csv(RAW/'players.csv', nrows=0).columns
    tm = pd.read_csv(RAW/'players.csv', usecols=required+[c for c in optional if c in header], dtype={'player_id':'string'})
    tm = tm[tm.player_id.isin(target_ids)].copy()
    if tm.player_id.duplicated().any() or set(tm.player_id) != target_ids:
        raise ValueError('Transfermarkt profiles do not provide exactly one row per target ID.')
    for c in optional:
        if c not in tm: tm[c] = pd.NA
    tm['full_name'] = (tm.first_name.fillna('')+' '+tm.last_name.fillna('')).str.strip()
    tm['dob_parsed'] = parse_dates(tm.date_of_birth)
    print('Reading Transfermarkt Premier League appearances...', flush=True)
    parts = []
    for chunk in pd.read_csv(RAW/'appearances.csv', usecols=['player_id','date','competition_id','minutes_played'], dtype={'player_id':'string'}, chunksize=50000):
        p = chunk[chunk.competition_id.eq('GB1') & chunk.player_id.isin(target_ids) & pd.to_numeric(chunk.minutes_played, errors='coerce').gt(0)][['player_id','date']].copy()
        if not p.empty:
            p['date'] = parse_dates(p.date)
            p = p[p.date.ge(pd.Timestamp('2016-07-01',tz='UTC')) & p.date.lt(pd.Timestamp('2026-07-01',tz='UTC'))]
            parts.append(p)
    tm_dates = date_sets(pd.concat(parts, ignore_index=True), 'player_id') if parts else {}
    print('Reading confirmed Opta playing records in batches...', flush=True)
    parts = []
    cols = ['competition','season','player_id','match_date','minsPlayed']
    for p in select_batches(OPTA/'opta_player_stats.parquet', cols, {'competition':['EPL'],'season':SEASONS}):
        p = p[pd.to_numeric(p.minsPlayed,errors='coerce').gt(0)][['player_id','match_date']].copy()
        if not p.empty:
            p['player_id'] = p.player_id.astype('string')
            p['date'] = parse_dates(p.match_date)
            parts.append(p[['player_id','date']])
    if not parts: raise ValueError('No confirmed Opta appearances found.')
    op_matches = pd.concat(parts, ignore_index=True)
    op_dates = date_sets(op_matches, 'player_id')
    ids = op_matches.player_id.dropna().unique().tolist()
    del op_matches, parts
    print(f'Opta players with confirmed appearances: {len(ids):,}', flush=True)
    profiles = list(select_batches(OPTA/'opta_players.parquet', ['player_id','player_name','first_name','last_name','dob'], {'player_id':ids}))
    if not profiles: raise ValueError('No matching Opta profiles found.')
    op = pd.concat(profiles, ignore_index=True)
    if op.player_id.duplicated().any(): raise ValueError('Duplicate Opta profile IDs; audit before matching.')
    op['dob_parsed'] = parse_dates(op.dob)
    print('Resolving identities...', flush=True)
    candidates, decisions = resolve(tm, op, tm_dates, op_dates)
    accepted = decisions[decisions.status.eq('accepted')].copy()
    if accepted.transfermarkt_id.duplicated().any() or accepted.opta_id.duplicated().any():
        raise AssertionError('Mapping is not one-to-one.')
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    accepted.to_csv(PROCESSED/'player_id_mapping.csv', index=False)
    decisions[~decisions.status.eq('accepted')].to_csv(RESULTS/'players_needing_review.csv', index=False)
    candidates.to_csv(RESULTS/'candidate_evidence.csv', index=False)
    decisions.to_csv(RESULTS/'all_identity_decisions.csv', index=False)
    print('\n=== MATCHING RESULTS ===')
    print(decisions.status.value_counts().to_string())
    print(f'Accepted mapping: {len(accepted):,}/{len(target_ids):,} ({100*len(accepted)/len(target_ids):.2f}%)')
    matched = base.player_id.isin(accepted.transfermarkt_id)
    coverage = base.assign(mapped=matched).groupby('split').mapped.agg(['size','sum','mean']).rename(columns={'size':'valuation_rows','sum':'mapped_rows','mean':'mapped_fraction'})
    print('\nValuation row coverage by split (identity only, not advanced-feature coverage):')
    print(coverage.to_string())
    coverage.to_csv(RESULTS/'mapping_coverage_by_split.csv')
    print('\nAccepted sample:')
    if len(accepted): print(accepted[['transfermarkt_name','opta_name','name_match','shared_match_dates']].head(12).to_string(index=False))
    print('\nSaved mapping:', PROCESSED/'player_id_mapping.csv')
    print('Saved review reports:', RESULTS)
    print('Original data files unchanged.')

if __name__=='__main__':
    main()
