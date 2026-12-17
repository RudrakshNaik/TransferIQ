"""TransferIQ Phase 12: explain frozen market-value models (no refitting).
Run: python src/explain_market_value.py
Uses up to 250 validation rows per model. Contributions are in log1p(EUR millions),
not euros. Load only your own trusted joblib artifacts.
"""
import os
for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '2'
import json
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from market_value_model import ROOT, RESULTS, MODELS, CAT, BASIC, ADV, GK, TARGET, load_data

OUT = ROOT / 'results' / 'explainability'
PLOTS = ROOT / 'plots' / 'explainability'
MAX_ROWS = 250


def explain_pipeline(model, X):
    """Return grouped SHAP contributions, base values, and pipeline predictions."""
    prep = model.named_steps['preprocessing']
    reg = model.named_steps['regression'].regressor_
    Z = np.asarray(prep.transform(X), dtype=float)
    names = prep.get_feature_names_out()
    # XGBoost exposes exact tree SHAP directly. HistGradientBoosting uses SHAP.
    if isinstance(reg, xgb.XGBRegressor):
        c = reg.get_booster().predict(xgb.DMatrix(Z, nthread=2), pred_contribs=True)
        values, base = np.asarray(c[:, :-1], dtype=float), np.asarray(c[:, -1], dtype=float)
    else:
        explainer = shap.TreeExplainer(reg, feature_perturbation='tree_path_dependent')
        exp = explainer(Z)
        values = np.asarray(exp.values, dtype=float)
        base = np.broadcast_to(np.asarray(exp.base_values, dtype=float).reshape(-1), (len(X),))
    if values.shape != Z.shape or not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError('Invalid SHAP output shape or values.')
    raw = np.asarray(reg.predict(Z), dtype=float)
    np.testing.assert_allclose(base + values.sum(axis=1), raw, rtol=1e-4, atol=1e-5)
    pred = np.asarray(model.predict(X), dtype=float)
    np.testing.assert_allclose(np.expm1(raw), pred, rtol=1e-4, atol=1e-5)
    # Group encoded categories and missingness indicators into original inputs.
    grouped = pd.DataFrame(0.0, index=X.index, columns=X.columns)
    for i, name in enumerate(names):
        block, col = name.split('__', 1)
        if block == 'category':
            matches = [f for f in CAT if col.startswith(f + '_')]
            if len(matches) != 1:
                raise ValueError(f'Cannot map encoded feature: {name}')
            feature = matches[0]
        else:
            feature = col.removeprefix('missingindicator_')
        if feature not in grouped:
            raise ValueError(f'Cannot map transformed feature: {name}')
        grouped[feature] += values[:, i]
    np.testing.assert_allclose(base + grouped.sum(axis=1).to_numpy(), raw, rtol=1e-4, atol=1e-5)
    return grouped, base, np.maximum(pred, 0), raw


def draw_global(importance, key):
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.feature, top.mean_abs_grouped_shap)
    ax.set_xlabel('Mean absolute grouped SHAP (log1p EUR millions)')
    ax.set_title(f'{key}: validation sample feature influence')
    fig.tight_layout(); fig.savefig(PLOTS / f'{key}_global.png', dpi=150); plt.close(fig)


def draw_local(row, key, name, date, label):
    top = row.loc[row.abs().nlargest(12).index].sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color=np.where(top.values >= 0, '#167d65', '#b34c4c'))
    ax.axvline(0, color='black', linewidth=.7)
    ax.set_xlabel('Grouped SHAP contribution (log1p EUR millions)')
    ax.set_title(f'{name} | {date} | {key}\nTop 12 contributions')
    fig.tight_layout(); fig.savefig(PLOTS / f'{key}_{label}.png', dpi=150); plt.close(fig)


def run_model(key, df, features):
    model = joblib.load(MODELS / f'validation_{key}.joblib')
    if list(model.feature_names_in_) != features:
        raise ValueError(f'Unexpected saved features for {key}')
    frame = df.sample(n=min(MAX_ROWS, len(df)), random_state=42).sort_values('valuation_date').reset_index(drop=True)
    X = frame[features]
    grouped, base, pred, raw = explain_pipeline(model, X)
    importance = grouped.abs().mean().sort_values(ascending=False).rename('mean_abs_grouped_shap').rename_axis('feature').reset_index()
    importance.to_csv(OUT / f'{key}_feature_importance.csv', index=False)
    draw_global(importance, key)
    meta = frame[['player_id','name','position','valuation_date',TARGET]].copy()
    meta['model'] = key
    meta['prediction_eur'] = pred * 1e6
    meta['base_log1p_eur_m'] = base
    meta['raw_prediction_log1p_eur_m'] = raw
    meta['shap_sum_log1p_eur_m'] = grouped.sum(axis=1)
    pd.concat([meta, grouped.add_prefix('shap__')], axis=1).to_csv(OUT / f'{key}_local_explanations.csv', index=False)
    # Choose the first chronological sampled record for each position, not best errors.
    examples = []
    for i, (_, subset) in enumerate(frame.groupby('position', dropna=False)):
        idx = subset.index[0]
        r = meta.loc[idx]
        for f in grouped.loc[idx].abs().nlargest(12).index:
            examples.append({**r.to_dict(), 'feature': f, 'input_value': X.loc[idx, f],
                             'shap_log1p_eur_m': grouped.loc[idx, f]})
        draw_local(grouped.loc[idx], key, r['name'], str(r['valuation_date'].date()), f'example_{i+1}')
    pd.DataFrame(examples).to_csv(OUT / f'{key}_example_contributions.csv', index=False)
    print(f'\n=== {key}: {len(frame)} validation rows ===')
    print(importance.head(15).round(5).to_string(index=False))
    print('Additivity check passed. Maximum residual:', f'{np.max(np.abs(base + grouped.sum(axis=1).to_numpy() - raw)):.8f}')
    print('Example predictions (historical):')
    print(meta.loc[[g.index[0] for _,g in frame.groupby('position',dropna=False)], ['name','position','valuation_date','prediction_eur']].to_string(index=False))
    return len(frame)


def main():
    OUT.mkdir(parents=True, exist_ok=True); PLOTS.mkdir(parents=True, exist_ok=True)
    selection = json.loads((RESULTS / 'validation_selection.json').read_text(encoding='utf-8'))
    winners = {w['experiment']: w for w in selection['winners']}
    expected = {'advanced_common': 'XGBoost', 'basic_full': 'HistGradientBoosting'}
    for k, name in expected.items():
        if winners[k]['model'] != name or winners[k]['target_transform'] != 'log1p':
            raise ValueError(f'Unexpected frozen model for {k}; explanation assumes log1p target.')
    df = load_data()
    val = df.loc[df.split.eq('validation')].copy()
    counts = {}
    counts['advanced_common'] = run_model('advanced_common', val[val.advanced_available], CAT+BASIC+ADV+GK)
    counts['basic_full'] = run_model('basic_full', val, CAT+BASIC)
    (OUT / 'explanation_metadata.json').write_text(json.dumps({'sample_split':'validation', 'sample_seed':42, 'rows':counts, 'units':'log1p(EUR millions)', 'model_refitted':False, 'grouping':'Sum encoded category and missing-indicator SHAP contributions per original feature before computing mean absolute influence.', 'note':'Explanations describe model behavior, not causality. Samples differ by cohort; not a direct importance comparison.'}, indent=2), encoding='utf-8')
    print('\nSaved reports:', OUT)
    print('Saved plots:', PLOTS)
    print('Frozen models unchanged. No test rows explained or used for tuning.')

if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
