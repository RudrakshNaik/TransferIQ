"""TransferIQ V2A: historical valuation features and rolling development backtests.
Run from project root: python src/market_value_v2.py
Requires existing src/market_value_model.py and its processed input CSV.
Never scores or trains on V1 test rows. No V1 files or models are modified.
Predicts the next published valuation conditional on a known prior valuation.
Earlier published values within each evaluation season are available sequentially.
"""
import os
for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '2'
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from market_value_model import ROOT, TARGET, CAT, BASIC, ADV, GK, load_data, preprocess, score

OUT = ROOT / 'results' / 'market_value_v2' / 'development'
FOLDS = (2020, 2021, 2022, 2023)
HISTORY = ['prior_value_m', 'prior_gap_days', 'second_prior_value_m',
           'prior_change_m', 'prior_change_pct', 'prior_change_gap_days']


def add_history(df):
    df = df.sort_values(['player_id', 'valuation_date']).copy().reset_index(drop=True)
    if df.player_id.isna().any() or df.duplicated(['player_id','valuation_date']).any():
        raise ValueError('Missing player IDs or duplicate player-date keys.')
    g = df.groupby('player_id', sort=False)
    df['prior_date'] = g.valuation_date.shift(1)
    df['second_prior_date'] = g.valuation_date.shift(2)
    df['prior_value_m'] = g[TARGET].shift(1) / 1e6
    df['second_prior_value_m'] = g[TARGET].shift(2) / 1e6
    df['prior_gap_days'] = (df.valuation_date - df.prior_date).dt.days
    df['prior_change_m'] = df.prior_value_m - df.second_prior_value_m
    df['prior_change_pct'] = 100 * df.prior_change_m / df.second_prior_value_m
    df['prior_change_gap_days'] = (df.prior_date - df.second_prior_date).dt.days
    if (df.prior_gap_days.dropna() <= 0).any() or (df.prior_change_gap_days.dropna() <= 0).any():
        raise ValueError('Non-strict historical dates.')
    return df


def estimator(kind):
    if kind == 'ridge':
        return Ridge(alpha=100)
    if kind == 'xgb':
        return XGBRegressor(n_estimators=180, max_depth=3, learning_rate=.05,
                            subsample=.85, colsample_bytree=.85, reg_lambda=10,
                            objective='reg:squarederror', tree_method='hist',
                            n_jobs=2, random_state=42, verbosity=0)
    return HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=20,
                                        learning_rate=.05, l2_regularization=5,
                                        min_samples_leaf=15, early_stopping=False,
                                        random_state=42)


def predict_config(train, val, kind, history, advanced, residual):
    cols = CAT + BASIC + (ADV + GK if advanced else []) + (HISTORY if history else [])
    # Reuse V1's explicit feature allowlist and missing goalkeeper handling.
    prep = preprocess(advanced)
    if history:
        prep = ColumnTransformer(list(prep.transformers) + [('history', Pipeline([
            ('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
            ('scale', StandardScaler())]), HISTORY)], remainder='drop')
    model = Pipeline([('preprocessing', prep), ('regression', estimator(kind))])
    y = train[TARGET].to_numpy(dtype=float) / 1e6
    if residual:
        y = y - train.prior_value_m.to_numpy(dtype=float)
    model.fit(train[cols], y)
    p = model.predict(val[cols])
    if residual:
        p = p + val.prior_value_m.to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite predictions.')
    return np.maximum(p, 0)


def metrics(frame):
    y, p = frame.actual_eur_m, frame.predicted_eur_m
    result = score(y, p) if len(frame) > 1 else {
        'mae_eur_m': float(abs(y-p).mean()), 'rmse_eur_m': float(abs(y-p).mean()),
        'median_ae_eur_m': float(abs(y-p).median()), 'r2': np.nan}
    return {'rows': len(frame), **result, 'mean_signed_error_eur_m': float((p-y).mean())}


def summarize(preds, keys):
    return pd.DataFrame([{**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **metrics(g)}
                         for k,g in preds.groupby(keys, observed=True, dropna=False)])


def run(df, out=OUT):
    if not df.split.isin(['train','validation']).all():
        raise ValueError('V1 test data is forbidden in development.')
    df = add_history(df)
    if not df.season_start.notna().all():
        raise ValueError('Missing season labels.')
    expected_season = df.valuation_date.dt.year - (df.valuation_date.dt.month < 7).astype(int)
    if not df.season_start.eq(expected_season).all():
        raise ValueError('Season/date mismatch. Check season definition before continuing.')
    pred_frames, coverage = [], []
    specs = [('PerformanceOnly_HGB', 'hgb', False, False, False),
             ('History_HGB_direct', 'hgb', True, False, False),
             ('History_Ridge_change', 'ridge', True, False, True),
             ('History_HGB_change', 'hgb', True, False, True),
             ('History_XGB_change', 'xgb', True, False, True)]
    for season in FOLDS:
        train_all = df[df.season_start < season]
        val_all = df[df.season_start == season]
        if train_all.empty or val_all.empty or train_all.valuation_date.max() >= val_all.valuation_date.min():
            raise ValueError(f'Invalid chronological fold: {season}')
        train = train_all[train_all.prior_value_m.notna()]
        val = val_all[val_all.prior_value_m.notna()]
        train_c = train[train.advanced_available]
        val_c = val[val.advanced_available]
        coverage.append({'season_start':season, 'all_validation_rows':len(val_all),
                         'prior_available_rows':len(val), 'no_prior_rows':len(val_all)-len(val),
                         'advanced_and_prior_rows':len(val_c), 'prior_training_rows':len(train),
                         'advanced_and_prior_training_rows':len(train_c)})
        if min(len(train),len(val),len(train_c),len(val_c)) < 2:
            raise ValueError(f'Insufficient eligible rows in {season}')
        print(f'\n=== {season}/{str(season+1)[-2:]} DEVELOPMENT: {len(train)} train, {len(val)}/{len(val_all)} validation with history; common {len(val_c)} ===', flush=True)
        for cohort, tr, va, configurations in [
            ('all_with_history', train, val, specs),
            ('common_with_history', train_c, val_c, [specs[0], specs[3],
                ('History_Advanced_HGB_change','hgb',True,True,True)])]:
            def record(name, p):
                z = va[['player_id','name','position','valuation_date','season_start','prior_date','prior_gap_days','prior_value_m']].copy()
                z['actual_eur_m'] = va[TARGET] / 1e6
                z['predicted_eur_m'] = p
                z['cohort'] = cohort
                z['model'] = name
                pred_frames.append(z)
                print(f'{cohort:20} {name:30} MAE={metrics(z)["mae_eur_m"]:.4f}M', flush=True)
            record('PriorValue', va.prior_value_m.to_numpy())
            for name, kind, hist, adv, residual in configurations:
                record(name, predict_config(tr, va, kind, hist, adv, residual))
    preds = pd.concat(pred_frames, ignore_index=True)
    aggregate = summarize(preds, ['cohort','model']).sort_values(['cohort','mae_eur_m','rmse_eur_m'])
    baseline = aggregate[aggregate.model.eq('PriorValue')].set_index('cohort').mae_eur_m
    aggregate['mae_reduction_vs_prior_eur_m'] = aggregate.cohort.map(baseline) - aggregate.mae_eur_m
    aggregate['relative_reduction_vs_prior_pct'] = 100 * aggregate.mae_reduction_vs_prior_eur_m / aggregate.cohort.map(baseline).replace(0,np.nan)
    bands = [0,10,25,50,100,np.inf]
    labels = ['<10M','10-<25M','25-<50M','50-<100M','100M+']
    preds['actual_value_band'] = pd.cut(preds.actual_eur_m, bins=bands, labels=labels, right=False)
    preds['prior_value_band'] = pd.cut(preds.prior_value_m, bins=bands, labels=labels, right=False)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coverage).to_csv(out/'history_coverage.csv', index=False)
    aggregate.to_csv(out/'development_comparison.csv', index=False)
    summarize(preds,['cohort','model','season_start']).to_csv(out/'season_comparison.csv',index=False)
    summarize(preds,['cohort','model','actual_value_band']).to_csv(out/'actual_value_band_comparison.csv',index=False)
    summarize(preds,['cohort','model','prior_value_band']).to_csv(out/'prior_value_band_comparison.csv',index=False)
    preds.to_csv(out/'development_predictions.csv',index=False)
    winners = aggregate.groupby('cohort',sort=False).head(1)
    (out/'protocol.json').write_text(json.dumps({'folds':list(FOLDS),'history_features':HISTORY,
        'selection':'pooled row-weighted development MAE, then RMSE',
        'winners':winners[['cohort','model']].to_dict('records'),
        'test_used':False,'evaluation':'sequential prior observed valuations allowed within each fold; no model refit during fold',
        'scope':'prior-value available records only; V1 test already viewed, new prospective holdout required'},indent=2),encoding='utf-8')
    print('\n=== HISTORY COVERAGE ===\n'+pd.DataFrame(coverage).to_string(index=False))
    print('\n=== POOLED DEVELOPMENT RESULTS (NOT FRESH TEST RESULTS) ===\n'+aggregate.round(4).to_string(index=False))
    elite = summarize(preds[preds.actual_value_band.eq('100M+')],['cohort','model']) if preds.actual_value_band.eq('100M+').any() else pd.DataFrame()
    print('\n=== ELITE RECORDS (ACTUAL VALUE >= EUR 100M; RETROSPECTIVE) ===\n'+(elite.round(4).to_string(index=False) if not elite.empty else 'No eligible rows.'))
    print('\nSaved:',out,'\nV1 files unchanged; no new deployment model saved. Fresh holdout still required.')
    return aggregate

if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run(load_data())
