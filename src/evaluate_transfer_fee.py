"""TransferIQ Phase 10C: frozen positive-reported-fee test evaluation.
Run: python src/evaluate_transfer_fee.py
No fitting, tuning, or test-based model selection. Load only trusted local artifacts.
Not a permanent-transfer or free-agent model; fees may include paid loans.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from transfer_fee_model import ROOT, TARGET, PRIOR, FEATURES, NUM, predict_bundle, metrics


def run(root=ROOT):
    root = Path(root)
    data = root / 'data' / 'processed' / 'pl_transfer_fee_candidates.csv'
    out = root / 'results' / 'transfer_fee' / 'test'
    out.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(root / 'models' / 'transfer_fee_validation.joblib')
    meta = bundle['metadata']
    if meta.get('features') != FEATURES or meta.get('output_unit') != 'EUR millions' or meta.get('selection_metric') != 'mae_eur_m' or meta.get('test_scored') is not False:
        raise ValueError('Unexpected Phase 10B model metadata.')
    columns = ['player_id', 'name', 'valuation_date', 'transfer_date', 'split', TARGET, PRIOR,
               *[c for c in NUM if c != 'prior_market_value_m'], 'position', 'from_club_name', 'to_club_name']
    df = pd.read_csv(data, usecols=columns, dtype={'player_id': 'string'})
    for c in ['valuation_date', 'transfer_date']:
        df[c] = pd.to_datetime(df[c], errors='raise')
    test = df.loc[df.split.eq('test')].copy().reset_index(drop=True)
    earlier = df.loc[df.split.isin(['train', 'validation'])]
    if len(test) < 2 or earlier.empty or earlier.transfer_date.max() >= test.transfer_date.min():
        raise ValueError('Invalid chronological split.')
    if test.player_id.isna().any() or test.duplicated(['player_id', 'transfer_date']).any():
        raise ValueError('Missing or duplicate test transfer keys.')
    if not test.valuation_date.lt(test.transfer_date).all() or not test.snapshot_age_days.between(1, 180).all():
        raise ValueError('Invalid test snapshot timing.')
    if not (test.snapshot_age_days == (test.transfer_date-test.valuation_date).dt.days).all():
        raise ValueError('Snapshot age does not match dates.')
    y = test[TARGET].to_numpy(dtype=float) / 1e6
    if not (np.isfinite(y) & (y > 0)).all():
        raise ValueError('Expected positive finite reported fees.')
    configs = [('selected', meta['winner'], bundle['selected']),
               ('prior_baseline', 'PriorMarketValue', bundle['prior_baseline']),
               ('median_baseline', 'MedianFee', bundle['median_baseline'])]
    if meta['winner'] != 'MedianFeeToValueRatio':
        configs.append(('ratio_baseline', 'MedianFeeToValueRatio', bundle['ratio_baseline']))
    report, preds = [], {}
    for key, name, model in configs:
        preds[key] = predict_bundle(model, test)
        report.append({'evaluation':key, 'model':name, 'rows':len(test), **metrics(y, preds[key])})
    report = pd.DataFrame(report)
    print('Frozen validation-selected model:', meta['winner'])
    print(f'Test: {len(test)} rows; unique players: {test.player_id.nunique()}')
    print(f'Dates: {test.transfer_date.min().date()} to {test.transfer_date.max().date()}')
    print('\n=== FINAL POSITIVE-FEE TEST RESULTS (EUR millions) ===')
    print(report.round(4).to_string(index=False))
    gain = float(np.mean(np.abs(y-preds['prior_baseline'])-np.abs(y-preds['selected'])))
    base_mae = float(np.mean(np.abs(y-preds['prior_baseline'])))
    relative = 100*gain/base_mae if base_mae > 0 else None
    print(f'Paired MAE reduction vs prior value: EUR {gain:.4f}M')
    if relative is not None:
        print(f'Relative reduction: {relative:.2f}%')
    # Player-cluster bootstrap: resample players with replacement, keeping all their rows.
    d = pd.DataFrame({'player_id':test.player_id, 'gain':np.abs(y-preds['prior_baseline'])-np.abs(y-preds['selected'])})
    clusters = d.groupby('player_id').gain.agg(['sum','count'])
    interval = None
    if len(clusters) >= 2:
        rng = np.random.default_rng(42)
        sums, counts = clusters['sum'].to_numpy(), clusters['count'].to_numpy()
        sample = rng.integers(0, len(clusters), size=(2000, len(clusters)))
        draws = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
        interval = np.quantile(draws, [.025, .975]).tolist()
        print(f'Player-cluster bootstrap 95% interval: [{interval[0]:.4f}, {interval[1]:.4f}]M')
    seasons = test.transfer_date.dt.year - (test.transfer_date.dt.month < 7).astype(int)
    group = []
    for season in sorted(seasons.unique()):
        mask = seasons.eq(season).to_numpy()
        a = float(np.mean(np.abs(y[mask]-preds['prior_baseline'][mask])))
        b = float(np.mean(np.abs(y[mask]-preds['selected'][mask])))
        group.append({'season_start':int(season),'rows':int(mask.sum()),'prior_mae_eur_m':a,'selected_mae_eur_m':b,'mae_reduction_eur_m':a-b})
    groups = pd.DataFrame(group)
    print('\n=== TEST RESULTS BY TRANSFER SEASON ===')
    print(groups.round(4).to_string(index=False))
    predictions = test[['player_id','name','valuation_date','transfer_date','from_club_name','to_club_name',TARGET,PRIOR]].copy()
    for key, values in preds.items():
        predictions[key+'_predicted_fee_eur'] = values*1e6
    report.to_csv(out/'test_model_comparison.csv', index=False)
    groups.to_csv(out/'test_by_season.csv', index=False)
    predictions.to_csv(out/'test_predictions.csv', index=False)
    summary = {'winner':meta['winner'], 'test_rows':len(test), 'unique_players':int(test.player_id.nunique()), 'mae_reduction_eur_m':gain,'relative_reduction_pct':relative,'player_cluster_bootstrap_95_interval_eur_m':interval,'target':meta['target'],'no_refitting':True}
    (out/'test_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\nSaved:', out)
    print('Frozen model unchanged. Do not tune against these test results.')
    print('WARNING: positive reported fees may include paid loans; no contract inputs.')
    return report


if __name__ == '__main__':
    run()
