"""TransferIQ Phase 9: evaluate frozen validation-selected models.
Run: python src/evaluate_market_value.py
No fitting, tuning or model selection is performed here. Saved predictions in EUR.
Only load locally generated trusted joblib files.
"""
import os
for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '2'
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from market_value_model import ROOT, DATA, RESULTS, MODELS, TARGET, CAT, BASIC, ADV, GK, score

OUT = RESULTS / 'test'
PLOTS = ROOT / 'plots' / 'market_value' / 'test'
COHORTS = ('basic_full', 'basic_common', 'advanced_common')
BASIC_FEATURES = CAT + BASIC
ADV_FEATURES = CAT + BASIC + ADV + GK


def load_test():
    columns = ['player_id', 'name', 'valuation_date', 'split', TARGET,
               'advanced_available', *ADV_FEATURES]
    df = pd.read_csv(DATA, usecols=columns, dtype={'player_id': 'string'})
    df['valuation_date'] = pd.to_datetime(df['valuation_date'], errors='raise')
    test = df[df.split.eq('test')].copy().reset_index(drop=True)
    earlier = df[df.split.isin(['train', 'validation'])]
    if earlier.empty or test.empty or earlier.valuation_date.max() >= test.valuation_date.min():
        raise ValueError('Invalid chronological split.')
    if test.duplicated(['player_id', 'valuation_date']).any():
        raise ValueError('Duplicate test valuation keys.')
    flags = test.advanced_available.astype(str).str.lower()
    if not flags.isin(['true', 'false', '1', '0']).all():
        raise ValueError('Invalid advanced_available flag.')
    test['advanced_available'] = flags.isin(['true', '1'])
    for c in [TARGET, *BASIC, *ADV, *GK]:
        test[c] = pd.to_numeric(test[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    if test[TARGET].isna().any() or test[TARGET].le(0).any():
        raise ValueError('Invalid test target.')
    for c in CAT:
        test[c] = test[c].astype(object).where(test[c].notna(), np.nan)
    return test


def predict(model, frame, features):
    if hasattr(model, 'feature_names_in_') and list(model.feature_names_in_) != features:
        raise ValueError('Saved model feature schema does not match the selected features.')
    pred = np.maximum(np.asarray(model.predict(frame[features]), dtype=float), 0.0)
    if not np.isfinite(pred).all():
        raise ValueError('Non-finite predictions.')
    return pd.Series(pred, index=frame.index)


def evaluate(frame, pred, label, selection):
    if not pred.index.equals(frame.index):
        raise ValueError('Prediction alignment error.')
    y = frame[TARGET] / 1e6
    metrics = score(y, pred)
    return {'evaluation': label, 'model': selection, 'rows': len(frame),
            'unique_players': frame.player_id.nunique(), **metrics,
            'mean_signed_error_eur_m': float((pred-y).mean())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    selection = json.loads((RESULTS / 'validation_selection.json').read_text(encoding='utf-8'))
    if selection.get('target_unit') != 'EUR millions' or selection.get('selection_metric') != 'validation MAE':
        raise ValueError('Unexpected Phase 8 selection metadata.')
    if selection.get('basic_features') != BASIC_FEATURES or selection.get('advanced_features') != ADV_FEATURES:
        raise ValueError('Phase 8 feature definitions differ.')
    winners = {w['experiment']: w for w in selection['winners']}
    if set(winners) != set(COHORTS):
        raise ValueError('Missing selected models.')
    print('Frozen validation-selected models (no refitting):')
    for key in COHORTS:
        w = winners[key]
        print(f"  {key}: {w['model']} / {w['target_transform']}")
    test = load_test()
    common = test[test.advanced_available].copy()
    if len(common) < 2 or len(test) < 2:
        raise ValueError('Not enough test records.')
    print(f'Test: {len(test):,} rows; common: {len(common):,}; fallback: {len(test)-len(common):,}')
    print(f'Dates: {test.valuation_date.min().date()} to {test.valuation_date.max().date()}')
    pred = {}
    for key in COHORTS:
        model = joblib.load(MODELS / f'validation_{key}.joblib')
        frame = test if key == 'basic_full' else common
        pred[key] = predict(model, frame, ADV_FEATURES if key == 'advanced_common' else BASIC_FEATURES)
    # Fixed routing rule, specified before observing test scores.
    hybrid = pred['basic_full'].copy()
    hybrid.loc[common.index] = pred['advanced_common']
    names = {k: f"{winners[k]['model']} / {winners[k]['target_transform']}" for k in COHORTS}
    rows = [evaluate(test, pred['basic_full'], 'basic_full_all', names['basic_full']),
            evaluate(common, pred['basic_full'].loc[common.index], 'basic_full_on_common', names['basic_full']),
            evaluate(common, pred['basic_common'], 'basic_common', names['basic_common']),
            evaluate(common, pred['advanced_common'], 'advanced_common', names['advanced_common']),
            evaluate(test, hybrid, 'hybrid_all', 'advanced if available; basic_full otherwise')]
    table = pd.DataFrame(rows)
    print('\n=== FINAL TEST RESULTS (EUR millions) ===')
    print(table[['evaluation','rows','mae_eur_m','rmse_eur_m','median_ae_eur_m','r2','mean_signed_error_eur_m']].round(4).to_string(index=False))
    base, adv = rows[2], rows[3]
    delta = base['mae_eur_m'] - adv['mae_eur_m']
    relative = 100*delta/base['mae_eur_m'] if base['mae_eur_m'] else np.nan
    print(f'\nCommon-cohort MAE improvement (basic minus advanced): EUR {delta:.4f}M ({relative:.2f}%)')
    table.to_csv(OUT / 'test_model_comparison.csv', index=False)
    predictions = test[['player_id','name','club','position','valuation_date','season_start',TARGET,'advanced_available']].copy()
    for key, p in pred.items():
        predictions[f'{key}_prediction_eur'] = p * 1e6
    predictions['hybrid_prediction_eur'] = hybrid * 1e6
    predictions['hybrid_absolute_error_eur'] = (predictions[TARGET] - predictions.hybrid_prediction_eur).abs()
    predictions.to_csv(OUT / 'test_predictions.csv', index=False)
    # Paired per-position and per-season MAE, same records per comparison.
    group_rows = []
    for field in ('position', 'season_start'):
        for group, frame in common.groupby(field, dropna=False):
            y = frame[TARGET] / 1e6
            b = float((pred['basic_common'].loc[frame.index]-y).abs().mean())
            a = float((pred['advanced_common'].loc[frame.index]-y).abs().mean())
            group_rows.append({'group_type': field, 'group': str(group), 'rows': len(frame),
                               'basic_mae_eur_m': b, 'advanced_mae_eur_m': a, 'mae_improvement_eur_m': b-a})
    groups = pd.DataFrame(group_rows)
    groups.to_csv(OUT / 'test_group_comparison.csv', index=False)
    print('\n=== COMMON TEST COHORT BY POSITION AND SEASON ===')
    print(groups.round(4).to_string(index=False))
    # Player-cluster bootstrap: descriptive interval, not independent-row sampling.
    errors = pd.DataFrame({'player_id': common.player_id,
        'delta': (pred['basic_common']-common[TARGET]/1e6).abs() - (pred['advanced_common']-common[TARGET]/1e6).abs()})
    clusters = errors.groupby('player_id').delta.agg(['sum','count']).to_numpy()
    rng = np.random.default_rng(42)
    estimates = np.empty(2000)
    for i in range(len(estimates)):
        sample = clusters[rng.integers(0, len(clusters), len(clusters))]
        estimates[i] = sample[:,0].sum()/sample[:,1].sum()
    lo, hi = np.quantile(estimates, [.025,.975])
    print(f'Player-cluster bootstrap 95% interval for MAE improvement: [{lo:.4f}, {hi:.4f}]M')
    (OUT / 'test_summary.json').write_text(json.dumps({'selection_locked': True, 'refit': False,
        'common_mae_improvement_eur_m': delta, 'relative_improvement_pct': None if not np.isfinite(relative) else relative,
        'player_cluster_bootstrap_95pct_eur_m': [float(lo),float(hi)],
        'note': 'Descriptive player-cluster interval; does not account for shared season or club shocks.'}, indent=2), encoding='utf-8')
    fig, ax = plt.subplots(figsize=(8,4.5))
    ax.bar(['Basic common','Advanced common'], [base['mae_eur_m'], adv['mae_eur_m']])
    ax.set_ylabel('MAE (EUR millions)'); ax.set_title('Held-out test: identical valuation records')
    fig.tight_layout(); fig.savefig(PLOTS/'common_mae_comparison.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,6))
    y = common[TARGET]/1e6; p = pred['advanced_common']
    limit = max(float(y.max()),float(p.max()))
    ax.scatter(y,p,s=9,alpha=.35); ax.plot([0,limit],[0,limit],linestyle='--')
    ax.set(xlabel='Published valuation (EUR millions)',ylabel='Predicted valuation (EUR millions)',title='Advanced model: held-out test')
    fig.tight_layout(); fig.savefig(PLOTS/'advanced_actual_vs_predicted.png',dpi=150); plt.close(fig)
    print('\nSaved reports:', OUT)
    print('Saved plots:', PLOTS)
    print('Frozen models unchanged. Do not tune against these test results.')

if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
