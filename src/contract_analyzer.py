"""TransferIQ Phase 11A: contract snapshot audit and rule-based status engine.

Run: python src/contract_analyzer.py [--as-of YYYY-MM-DD]
Optional: --snapshot-date YYYY-MM-DD (only if known from source documentation).
Optional: --verified-file path/to/manually_verified_contracts.csv

Profile snapshot expiry is NOT proof of current employment or free agency.
Only manually sourced, date-specific confirmations enable a confirmed label.
No model fitting, historical contract reconstruction or online scraping.
"""
from pathlib import Path
from datetime import date, timedelta
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VERIFY_COLS = ['player_id', 'as_of_date', 'verified_status', 'verified_club_name',
               'verified_expiry_date', 'source_url', 'notes']
VALID_STATUSES = {'under_contract', 'free_agent'}


def parse_date(value):
    if pd.isna(value):
        return None
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except (ValueError, TypeError):
        return None


def date_arg(value):
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected YYYY-MM-DD') from exc


def text(value):
    return '' if pd.isna(value) else str(value).strip()


def snapshot_label(expiry, as_of):
    if expiry is None:
        return 'expiry_unknown', None
    remaining = (expiry - as_of).days
    if remaining < 0:
        return 'listed_expiry_passed', remaining
    if remaining == 0:
        return 'listed_expiry_today', remaining
    if remaining <= 180:
        return 'listed_expiry_within_180_days', remaining
    if remaining <= 365:
        return 'listed_expiry_within_365_days', remaining
    return 'listed_expiry_over_365_days', remaining


def verified_decision(record, as_of):
    """A human supplies evidence; this function checks consistency, not the web."""
    if record is None:
        return 'unverified', None, None, 'no_manual_confirmation'
    if parse_date(record['as_of_date']) != as_of:
        return 'unverified', None, None, 'confirmation_not_for_requested_date'
    status = text(record['verified_status']).lower()
    source = text(record['source_url'])
    if status not in VALID_STATUSES or not source.startswith(('https://', 'http://')):
        return 'unverified', None, None, 'missing_or_invalid_confirmation'
    expiry = parse_date(record['verified_expiry_date'])
    if status == 'free_agent':
        if text(record['verified_club_name']) or (expiry and expiry >= as_of):
            return 'unverified', None, None, 'conflicting_free_agent_confirmation'
        return 'confirmed_free_agent_manual', None, 0, 'manual_source_supplied'
    if not text(record['verified_club_name']) or (expiry and expiry < as_of):
        return 'unverified', None, None, 'conflicting_contract_confirmation'
    if expiry is None:
        return 'confirmed_under_contract_expiry_unknown_manual', None, None, 'manual_source_supplied'
    days = (expiry-as_of).days
    status = ('confirmed_contract_expires_today_manual' if days == 0 else
              'confirmed_expiring_within_180_days_manual' if days <= 180 else
              'confirmed_expiring_within_365_days_manual' if days <= 365 else
              'confirmed_under_contract_manual')
    return status, days, None, 'manual_source_supplied'


def build(root=ROOT, as_of=None, snapshot_date=None, verified_file=None):
    root = Path(root)
    as_of = as_of or date.today()
    if snapshot_date and snapshot_date > as_of:
        raise ValueError('Snapshot date cannot be after the requested as-of date.')
    raw = root/'data'/'raw'
    processed = root/'data'/'processed'
    out = root/'results'/'contracts'
    out.mkdir(parents=True, exist_ok=True)
    header = pd.read_csv(raw/'players.csv', nrows=0).columns.tolist()
    print('Player CSV columns:', ', '.join(header))
    required = {'player_id', 'name', 'contract_expiration_date'}
    if not required.issubset(header):
        raise ValueError(f'Missing profile columns: {sorted(required-set(header))}')
    optional = ['current_club_id', 'current_club_name', 'current_club_domestic_competition_id', 'last_season']
    cols = ['player_id','name','contract_expiration_date'] + [c for c in optional if c in header]
    p = pd.read_csv(raw/'players.csv', usecols=cols, dtype='string')
    for c in optional:
        if c not in p:
            p[c] = pd.NA
    p['player_id'] = p.player_id.str.strip()
    if p.player_id.isna().any() or p.player_id.eq('').any() or p.player_id.duplicated().any():
        raise ValueError('Missing or repeated player profile IDs.')
    historical = pd.read_csv(processed/'pl_market_value.csv', usecols=['player_id'], dtype='string')
    target_ids = set(historical.player_id.dropna().str.strip())
    p['historical_target_player'] = p.player_id.isin(target_ids)
    p['listed_epl_profile'] = p.current_club_domestic_competition_id.str.strip().eq('GB1').fillna(False)
    # Include historical cohort (may have departed or retired) AND all snapshot EPL profiles.
    p = p.loc[p.historical_target_player | p.listed_epl_profile].copy()
    manual = {}
    if verified_file:
        v = pd.read_csv(verified_file, dtype='string')
        if not set(VERIFY_COLS).issubset(v.columns):
            raise ValueError(f'Verification file needs columns: {VERIFY_COLS}')
        v['player_id'] = v.player_id.str.strip()
        v = v.loc[v.as_of_date.map(parse_date).eq(as_of)].copy()
        if v.player_id.isna().any() or v.player_id.duplicated().any():
            raise ValueError('Missing or duplicate IDs in as-of verification rows.')
        manual = {r['player_id']: r for r in v.to_dict('records')}
        print('Manual verification rows outside selected cohort:', len(set(manual)-set(p.player_id)))
    records = []
    for r in p.to_dict('records'):
        expiry = parse_date(r['contract_expiration_date'])
        label, days = snapshot_label(expiry, as_of)
        rec = manual.get(r['player_id'])
        confirmed, verified_days, conventional_fee, reason = verified_decision(rec, as_of)
        records.append({
            **r, 'as_of_date': as_of.isoformat(),
            'snapshot_date': snapshot_date.isoformat() if snapshot_date else None,
            'snapshot_age_days': (as_of-snapshot_date).days if snapshot_date else None,
            'listed_expiry_date': expiry.isoformat() if expiry else None,
            'listed_days_to_expiry': days, 'snapshot_contract_flag': label,
            'current_contract_status': confirmed, 'verified_days_to_expiry': verified_days,
            'verified_expiry_date': text(rec['verified_expiry_date']) if rec else None,
            'verified_club_name': text(rec['verified_club_name']) if rec else None,
            'conventional_fee_override_eur': conventional_fee,
            'confirmation_reason': reason,
            'verification_source_url': text(rec['source_url']) if rec else None,
            'verification_notes': text(rec['notes']) if rec else None,
        })
    if not records:
        raise ValueError('No players in selected cohort. Check input files.')
    result = pd.DataFrame(records)
    result = result.sort_values(['listed_epl_profile','listed_days_to_expiry','player_id'],
                                ascending=[False,True,True], na_position='last')
    path = processed/'pl_contract_status.csv'
    result.to_csv(path, index=False)
    counts = result.groupby(['listed_epl_profile','snapshot_contract_flag']).size().rename('players').reset_index()
    counts.to_csv(out/'snapshot_contract_counts.csv', index=False)
    review = result.loc[result.listed_epl_profile & result.current_contract_status.eq('unverified')].copy()
    review.to_csv(out/'epl_profiles_needing_verification.csv', index=False)
    template = out/'manual_contract_verification_template.csv'
    if not template.exists():
        pd.DataFrame(columns=VERIFY_COLS).to_csv(template, index=False)
    print('\n=== CONTRACT SNAPSHOT AUDIT ===')
    print('As-of date:', as_of)
    print('Profile snapshot date:', snapshot_date or 'UNKNOWN (not assumed from valuation dates)')
    print('Historical target IDs:', len(target_ids))
    print('Historical target IDs found:', int(result.historical_target_player.sum()))
    print('Selected unique profiles:', len(result))
    print('Profiles labelled EPL in archive:', int(result.listed_epl_profile.sum()))
    print('Profiles with parseable listed expiry:', int(result.listed_expiry_date.notna().sum()))
    print('\n=== LISTED EPL PROFILES: SNAPSHOT FLAGS (NOT LIVE STATUS) ===')
    print(result.loc[result.listed_epl_profile,'snapshot_contract_flag'].value_counts().to_string())
    print('\n=== CURRENT CONTRACT STATUS (ALL SELECTED PROFILES) ===')
    print(result.current_contract_status.value_counts().to_string())
    print('Confirmed free agents (manual evidence):', int(result.current_contract_status.eq('confirmed_free_agent_manual').sum()))
    print('EPL-labelled profiles needing verification:', len(review))
    print('\nSaved:', path)
    print('Reports:', out)
    print('Historical profile fields do not prove current club, renewal, options, retirement or free agency.')
    print('Only manually supplied as-of evidence can enable a zero conventional fee override.')
    print('Manual source URLs are not independently checked by this script.')
    print('Other signing costs may apply. Existing models and original data unchanged.')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', type=date_arg, default=date.today())
    parser.add_argument('--snapshot-date', type=date_arg, default=None)
    parser.add_argument('--verified-file', type=Path, default=None)
    args = parser.parse_args()
    build(as_of=args.as_of, snapshot_date=args.snapshot_date, verified_file=args.verified_file)
