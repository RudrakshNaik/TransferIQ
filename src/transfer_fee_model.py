"""TransferIQ Phase 10B: exploratory positive-reported-fee regression.
Run: python src/transfer_fee_model.py
Not a permanent-transfer, free-agent, or pre-negotiation forecasting model.
Transaction types are unverified; only positive reported fees are included.
Select on validation MAE; never fit or score on test rows here.
"""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'reported_fee_eur'
PRIOR = 'prior_market_value_in_eur'
NUM = ['prior_market_value_m', 'age', 'snapshot_age_days', 'appearances_365d',
       'minutes_played_365d', 'goals_365d', 'assists_365d']
CAT = ['position']
FEATURES = NUM + CAT


def prepare(frame):
    """Only pre-effective-date inputs; no transfer-table valuation or target."""
    x = frame.copy()
    x['prior_market_value_m'] = pd.to_numeric(x[PRIOR], errors='coerce') / 1e6
    if not (np.isfinite(x.prior_market_value_m) & x.prior_market_value_m.gt(0)).all():
        raise ValueError('Prior market valuations must be finite and positive.')
    for c in NUM:
        x[c] = pd.to_numeric(x[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    for c in CAT:
        x[c] = x[c].astype('object').where(x[c].notna(), np.nan)
    return x[FEATURES]


def pipeline(regressor):
    pre = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                          ('scale', StandardScaler())]), NUM),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='Unknown')),
                          ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), CAT),
    ])
    return Pipeline([('preprocess', pre), ('regressor', regressor)])


def predict_bundle(bundle, frame):
    """Return fee estimates in EUR millions, conditional on a positive-fee move."""
    x = prepare(frame)
    kind = bundle['kind']
    if kind == 'median':
        pred = np.full(len(x), bundle['constant_m'])
    elif kind == 'prior':
        pred = x.prior_market_value_m.to_numpy()
    elif kind == 'ratio':
        pred = x.prior_market_value_m.to_numpy() * bundle['ratio']
    elif kind == 'regression':
        pred = bundle['estimator'].predict(x)
    else:
        raise ValueError(f'Unknown prediction kind: {kind}')
    # Nonnegative estimates; not a decision that a transfer is free.
    pred = np.maximum(np.asarray(pred, dtype=float), 0.0)
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite predictions.')
    return pred


def metrics(y, pred):
    return dict(mae_eur_m=float(mean_absolute_error(y, pred)),
                rmse_eur_m=float(np.sqrt(mean_squared_error(y, pred))),
                median_ae_eur_m=float(median_absolute_error(y, pred)),
                r2=float(r2_score(y, pred)),
                mean_signed_error_eur_m=float(np.mean(pred-y)))


def run(root=ROOT):
    root = Path(root)
    data = root/'data'/'processed'/'pl_transfer_fee_candidates.csv'
    out = root/'results'/'transfer_fee'/'validation'
    models = root/'models'
    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    columns = ['player_id', 'name', 'valuation_date', 'transfer_date', 'split', TARGET, PRIOR,
               'age', 'snapshot_age_days', 'appearances_365d', 'minutes_played_365d',
               'goals_365d', 'assists_365d', 'position', 'from_club_name', 'to_club_name']
    df = pd.read_csv(data, usecols=columns, dtype={'player_id': 'string'})
    dev = df.loc[df.split.isin(['train','validation'])].copy()
    del df
    for c in ['valuation_date','transfer_date']:
        dev[c] = pd.to_datetime(dev[c], errors='raise')
    if not dev.valuation_date.lt(dev.transfer_date).all():
        raise ValueError('Valuation must be strictly before transfer effective date.')
    if not dev.snapshot_age_days.between(1,180).all():
        raise ValueError('Invalid snapshot age.')
    if not (np.isfinite(dev[TARGET]) & dev[TARGET].gt(0)).all():
        raise ValueError('Expected positive finite reported fees only.')
    train = dev[dev.split.eq('train')].copy()
    val = dev[dev.split.eq('validation')].copy()
    if len(train) < 10 or len(val) < 2:
        raise ValueError('Insufficient development records.')
    if train.transfer_date.max() >= val.transfer_date.min():
        raise ValueError('Training and validation dates overlap.')
    xtr, xv = prepare(train), prepare(val)
    ytr = train[TARGET].to_numpy(dtype=float)/1e6
    yv = val[TARGET].to_numpy(dtype=float)/1e6
    ratio = float(np.median(ytr/xtr.prior_market_value_m.to_numpy()))
    configs = [
        ('MedianFee', {'kind':'median','constant_m':float(np.median(ytr))}),
        ('PriorMarketValue', {'kind':'prior'}),
        ('MedianFeeToValueRatio', {'kind':'ratio','ratio':ratio}),
    ]
    for name, reg in [
        ('Ridge_alpha10', Ridge(alpha=10)),
        ('Ridge_alpha100', Ridge(alpha=100)),
        ('ShallowDecisionTree', DecisionTreeRegressor(max_depth=3, min_samples_leaf=10, random_state=42)),
        ('ShallowRandomForest', RandomForestRegressor(n_estimators=100, max_depth=4,
                                                       min_samples_leaf=8, n_jobs=2, random_state=42)),
    ]:
        est = pipeline(reg).fit(xtr, ytr)
        configs.append((name, {'kind':'regression','estimator':est}))
    print(f'Train: {len(train)}; validation: {len(val)}; inputs: {len(FEATURES)}')
    print('Training median fee / prior value ratio:', round(ratio, 4))
    print('\n=== EXPLORATORY POSITIVE-FEE VALIDATION (EUR millions) ===')
    results, bundles = [], {}
    predictions = val[['player_id','name','transfer_date','from_club_name','to_club_name',TARGET,PRIOR]].copy()
    for name, bundle in configs:
        pred = predict_bundle(bundle, val)
        results.append({'model':name, **metrics(yv,pred)})
        predictions[name+'_predicted_fee_eur'] = pred*1e6
        bundles[name] = bundle
    report = pd.DataFrame(results).sort_values('mae_eur_m', kind='stable')
    print(report.round(4).to_string(index=False))
    winner = str(report.iloc[0].model)
    prior_mae = float(report.loc[report.model.eq('PriorMarketValue'),'mae_eur_m'].iloc[0])
    gain = prior_mae - float(report.iloc[0].mae_eur_m)
    print('\nSelected by validation MAE:', winner)
    print(f'MAE reduction vs prior-market-value baseline: EUR {gain:.4f}M')
    if prior_mae > 0:
        print(f'Relative reduction: {100*gain/prior_mae:.2f}%')
    report.to_csv(out/'validation_model_comparison.csv', index=False)
    predictions.to_csv(out/'validation_predictions.csv', index=False)
    meta = {'winner':winner, 'train_rows':len(train), 'validation_rows':len(val),
            'selection_metric':'mae_eur_m', 'features':FEATURES,
            'output_unit':'EUR millions', 'target':'positive reported fee, transaction type unverified',
            'ratio_baseline':ratio, 'test_scored':False}
    (out/'validation_selection.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    joblib.dump({'metadata':meta,'selected':bundles[winner],
                 'prior_baseline':bundles['PriorMarketValue'],
                 'median_baseline':bundles['MedianFee'],
                 'ratio_baseline':bundles['MedianFeeToValueRatio']}, models/'transfer_fee_validation.joblib')
    print('\nSaved:', out)
    print('Saved:', models/'transfer_fee_validation.joblib')
    print('WARNING: transaction types unverified; positive fees may include paid loans.')
    print('No contract inputs. Effective-date estimation only. Not a free-agent classifier.')
    print('Test records not fitted, selected on, or evaluated. Market value models unchanged.')
    return report


if __name__ == '__main__':
    run()
