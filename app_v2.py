"""TransferIQ V1 + V2: local, historical football scouting dashboard.
Run from the project root: python -m streamlit run app_v2.py
Read-only: uses previously trained local models and processed CSVs, never fits.
Only load joblib artifacts that you generated and trust.
"""
import os
for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '2'
from pathlib import Path
import sys
import hashlib
import json
import unicodedata
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from market_value_model import CAT, BASIC, ADV, GK, TARGET

DATA = ROOT / 'data' / 'processed'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
BASIC_FEATURES = CAT + BASIC
ADV_FEATURES = BASIC_FEATURES + ADV + GK


def flag(series):
    return series.astype(str).str.strip().str.lower().isin(['true', '1'])


def euro(value):
    return 'Unavailable' if pd.isna(value) else f'€{float(value)/1e6:,.2f}M'


def normalized(value):
    return ''.join(c for c in unicodedata.normalize('NFKD', str(value).casefold())
                   if not unicodedata.combining(c))


def readable(name):
    return name.removeprefix('opta_').replace('_365d', ' (365d)').replace('_per90', ' / 90').replace('_pct', ' %').replace('_', ' ').title()


def read_features(path):
    df = pd.read_csv(path, dtype={'player_id': 'string'})
    df['valuation_date'] = pd.to_datetime(df.valuation_date, errors='raise')
    if df.duplicated(['player_id','valuation_date']).any():
        raise ValueError('Duplicate valuation records.')
    flags = df.advanced_available.astype(str).str.lower()
    if not flags.isin(['true','false','1','0']).all():
        raise ValueError('Unexpected advanced-availability flags.')
    df['advanced_available'] = flag(df.advanced_available)
    for c in [TARGET, *BASIC, *ADV, *GK]:
        df[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf,-np.inf], np.nan)
    for c in CAT:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df.sort_values('valuation_date').reset_index(drop=True)


def predict_rows(df, basic, advanced):
    """The same fixed routing and EUR conversion as Phase 9."""
    out = df.copy()
    out['prediction_eur'] = np.nan
    out['model_used'] = 'Basic · HistGradientBoosting'
    out.loc[out.advanced_available, 'model_used'] = 'Advanced · XGBoost'
    for mask, model, features in [(~out.advanced_available, basic, BASIC_FEATURES),
                                  (out.advanced_available, advanced, ADV_FEATURES)]:
        if list(model.feature_names_in_) != features:
            raise ValueError('Saved model feature list differs from dashboard schema.')
        if mask.any():
            with threadpool_limits(limits=2):
                pred = np.maximum(np.asarray(model.predict(out.loc[mask,features]), dtype=float),0)*1e6
            if not np.isfinite(pred).all():
                raise ValueError('Nonfinite market predictions.')
            out.loc[mask,'prediction_eur'] = pred
    out['prediction_gap_eur'] = out.prediction_eur - out[TARGET]
    return out


@st.cache_resource(show_spinner=False)
def load_models(basic_stamp, adv_stamp, fee_stamp):
    basic = joblib.load(MODELS/'validation_basic_full.joblib')
    advanced = joblib.load(MODELS/'validation_advanced_common.joblib')
    fee = joblib.load(MODELS/'transfer_fee_validation.joblib')['selected']
    if fee['kind'] != 'ratio' or not np.isfinite(fee['ratio']) or fee['ratio'] <= 0:
        raise ValueError('Expected the frozen positive fee-to-value ratio winner.')
    return basic, advanced, float(fee['ratio'])


@st.cache_data(show_spinner=False)
def load_predictions(data_stamp, basic_stamp, adv_stamp, fee_stamp):
    basic, advanced, _ = load_models(basic_stamp, adv_stamp, fee_stamp)
    return predict_rows(read_features(DATA/'pl_market_value_enriched.csv'), basic, advanced)


@st.cache_data(show_spinner=False)
def read_csv_cached(path, stamp):
    return pd.read_csv(path, dtype={'player_id':'string'})


def optional_csv(path):
    return read_csv_cached(str(path), path.stat().st_mtime_ns) if path.is_file() else None


def latest_as_of(df, cutoff):
    return df.loc[df.valuation_date.le(pd.Timestamp(cutoff))].sort_values('valuation_date').drop_duplicates('player_id', keep='last').copy()


def fee_estimate(value, ratio):
    return float(value)*ratio if pd.notna(value) and np.isfinite(value) and value>0 else np.nan


def verified_free(row):
    # The contract audit is date-specific, and its evidence is manually supplied.
    return (row.get('current_contract_status') == 'confirmed_free_agent_manual'
            and pd.notna(row.get('conventional_fee_override_eur'))
            and float(row['conventional_fee_override_eur']) == 0
            and str(row.get('verification_source_url','')).startswith(('https://','http://')))


def table(frame, columns, rename=None):
    st.dataframe(frame[columns].rename(columns=rename or {}), hide_index=True, use_container_width=True)


def stat_display(row, fields):
    records = []
    for col,label in fields:
        v = row.get(col, np.nan)
        formatted = '—' if pd.isna(v) else (f'{v:,.1f}%' if col.endswith('_pct') else f'{v:,.2f}' if col.endswith('per90') else f'{v:,.0f}')
        records.append({'Statistic':label,'Value':formatted})
    st.dataframe(pd.DataFrame(records), hide_index=True, use_container_width=True)


# V2 pages deliberately use the verified retrospective archive, not a live forecast.
V2_ROOT = RESULTS / 'market_value_v2'
V2_EXPL = V2_ROOT / 'explainability'
V2_FROZEN = V2_ROOT / 'frozen_candidate'
V2_PRED = 'hybrid_V2C_90d_eur'
V2_KEYS = ['player_id', 'valuation_date']
ROUTE_LABELS = {'advanced_history':'Advanced V2C', 'basic_history':'Basic V2C',
                'v1_performance_only':'V1 fallback — no prior value'}


def file_sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_v2_tables(display, audit, archive):
    """Validate keys, target, model outputs, prior and route before presenting V2."""
    display = display.copy(); audit = audit.copy(); archive = archive.copy()
    for f in (display, audit, archive):
        f['player_id'] = f.player_id.astype('string')
        f['valuation_date'] = pd.to_datetime(f.valuation_date, errors='raise')
        if f[V2_KEYS].isna().any().any() or f.duplicated(V2_KEYS).any():
            raise ValueError('Missing or repeated player/date keys in V2 inputs')
    fields = [TARGET,'route','prior_date','prior_prediction_eur','v1_prediction_eur',
              'basic_V2C_90d_eur','advanced_V2C_90d_eur',V2_PRED]
    z = display.merge(audit[V2_KEYS+fields], on=V2_KEYS, how='outer',
                      suffixes=('','_audit'), validate='one_to_one', indicator=True)
    if not z._merge.eq('both').all():
        raise ValueError('V2 display keys differ from frozen retrospective archive')
    for c in fields:
        if c in ('route','prior_date'):
            if not z[c].fillna('').eq(z[c+'_audit'].fillna('')).all():
                raise ValueError('V2 display differs from audit: '+c)
        else:
            np.testing.assert_allclose(z[c], z[c+'_audit'], rtol=1e-9, atol=.01, equal_nan=True)
    archive = archive.loc[archive.split.eq('test'), V2_KEYS+[TARGET,'advanced_available','prediction_eur']]
    z = display.merge(archive,on=V2_KEYS,how='outer',suffixes=('','_original'),validate='one_to_one',indicator=True)
    if not z._merge.eq('both').all() or not z[TARGET].eq(z[TARGET+'_original']).all():
        raise ValueError('V2 archive does not match the original historical evaluation records')
    np.testing.assert_allclose(z.v1_prediction_eur,z.prediction_eur,rtol=1e-7,atol=.1)
    has = z.prior_prediction_eur.notna()
    common = has & z.advanced_available
    expected = np.select([common,has],['advanced_history','basic_history'],default='v1_performance_only')
    if not np.array_equal(expected,z.route.to_numpy()):
        raise ValueError('Unexpected V2 prediction routes')
    dates = pd.to_datetime(z.prior_date,errors='raise')
    if not dates.notna().eq(has).all() or not dates[has].lt(z.loc[has,'valuation_date']).all():
        raise ValueError('Prior valuation dates are missing or not strictly historical')
    if not np.isfinite(z.loc[has,'prior_prediction_eur']).all() or not z.loc[has,'prior_prediction_eur'].gt(0).all():
        raise ValueError('Invalid previous valuations')
    expected_p = z.v1_prediction_eur.copy()
    expected_p.loc[has] = z.loc[has,'basic_V2C_90d_eur']
    expected_p.loc[common] = z.loc[common,'advanced_V2C_90d_eur']
    np.testing.assert_allclose(expected_p,z[V2_PRED],rtol=1e-9,atol=.01)
    if not np.isfinite(z[V2_PRED]).all() or not z[V2_PRED].ge(0).all():
        raise ValueError('Invalid V2 predictions')
    out = display.copy()
    out['route_label'] = out.route.map(ROUTE_LABELS)
    out['v2_abs_error_eur'] = (out[V2_PRED]-out[TARGET]).abs()
    out['v1_abs_error_eur'] = (out.v1_prediction_eur-out[TARGET]).abs()
    out['prior_or_v1_eur'] = out.prior_prediction_eur.fillna(out.v1_prediction_eur)
    return out.sort_values('valuation_date').reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_v2_archive(stamps, original):
    policy = json.loads((V2_EXPL/'dashboard_policy.json').read_text(encoding='utf-8'))
    manifest = json.loads((V2_FROZEN/'manifest.json').read_text(encoding='utf-8'))
    if policy['dashboard_candidate'] != 'V2C_90d':
        raise ValueError('Unexpected V2 dashboard policy')
    if policy['bundle_sha256'] != manifest['bundle_sha256'] or file_sha256(MODELS/'market_value_v2_frozen.joblib') != manifest['bundle_sha256']:
        raise ValueError('Frozen bundle hash mismatch')
    path = V2_FROZEN/'retrospective'/'predictions.csv'
    if file_sha256(path) != policy['retrospective_predictions_sha256']:
        raise ValueError('Retrospective prediction archive hash mismatch')
    if file_sha256(DATA/'pl_market_value_enriched.csv') != manifest['source_hashes']['enriched_csv']:
        raise ValueError('Original feature archive changed since freezing')
    return verify_v2_tables(pd.read_csv(V2_EXPL/'dashboard_retrospective_predictions.csv',dtype={'player_id':'string'}),
                            pd.read_csv(path,dtype={'player_id':'string'}), original)


def v2_local_explanation(row):
    if row.route == 'v1_performance_only':
        st.info('No previous valuation: the displayed result is the V1 fallback. Use Player explorer for V1 SHAP.'); return
    tier = 'advanced' if row.route == 'advanced_history' else 'basic'
    saved = optional_csv(V2_EXPL/f'{tier}_local_explanations.csv')
    if saved is None:
        st.info('Saved V2 SHAP explanations are unavailable. Run src/explain_market_value_v2.py.'); return
    saved['valuation_date'] = pd.to_datetime(saved.valuation_date,errors='raise')
    found = saved.loc[saved.player_id.eq(row.player_id)&saved.valuation_date.eq(row.valuation_date)]
    if len(found) != 1:
        st.info('No precomputed SHAP explanation for this snapshot. V2 SHAP currently covers the sampled records and four named case studies.'); return
    x = found.iloc[0]
    contributions = pd.to_numeric(x[[c for c in found.columns if c.startswith('shap__')]], errors='raise')
    if contributions.empty or not np.isfinite(contributions.to_numpy(dtype=float)).all():
        st.warning('Invalid saved SHAP values.'); return
    total = x.prior_value_m + x.base_residual_eur_m + contributions.sum() + x.clipping_adjustment_eur_m
    if not (np.isclose(total*1e6,row[V2_PRED],atol=.1,rtol=1e-8) and
            np.isclose(x.prediction_eur,row[V2_PRED],atol=.1,rtol=1e-8) and
            np.isclose(x.prior_value_m*1e6,row.prior_prediction_eur,atol=.1,rtol=1e-8) and
            np.isclose(x.base_residual_eur_m+contributions.sum(),x.predicted_change_before_clip_eur_m,atol=1e-6)):
        st.warning('Saved explanation does not reconstruct the displayed prediction.'); return
    top = contributions.loc[contributions.abs().nlargest(15).index].sort_values().rename_axis('Feature').reset_index(name='Contribution (€M)')
    top['Feature'] = top.Feature.str.removeprefix('shap__').map(readable)
    top['Direction'] = np.where(top['Contribution (€M)']>=0,'Increases residual','Decreases residual')
    st.plotly_chart(px.bar(top,x='Contribution (€M)',y='Feature',orientation='h',color='Direction'),use_container_width=True)
    st.dataframe(pd.DataFrame({'Term':['Previous published value','Base residual','Sum of all SHAP contributions','Clipping adjustment','Reconstructed prediction'],
                 'EUR millions':[x.prior_value_m,x.base_residual_eur_m,contributions.sum(),x.clipping_adjustment_eur_m,total]}),hide_index=True,use_container_width=True)
    st.caption('Top 15 contributions shown; reconstruction includes every feature. SHAP explains the residual, not causal effects. The prior value is a separate anchor.')


def v2_page(page, original):
    st.header(page)
    st.warning('V2 historical forecasts for 2024/25–2025/26 only. Previously viewed retrospective archive; no live forecast or fresh independent test. Earlier V1 pages cover the wider historical dataset.')
    files = [V2_EXPL/'dashboard_policy.json',V2_EXPL/'dashboard_retrospective_predictions.csv',
             V2_FROZEN/'manifest.json',V2_FROZEN/'retrospective'/'predictions.csv',MODELS/'market_value_v2_frozen.joblib',DATA/'pl_market_value_enriched.csv']
    missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file()]
    if missing:
        st.error('Missing V2 files: '+', '.join(missing)); return
    try:
        df = load_v2_archive(tuple(p.stat().st_mtime_ns for p in files), original)
    except Exception as exc:
        st.error('V2 archive verification failed: '+str(exc)); return
    if df.empty:
        st.info('No retrospective V2 records.'); return
    if page == 'V2 overview':
        a,b,c,d = st.columns(4)
        a.metric('Historical records',f'{len(df):,}')
        b.metric('History-aware coverage',f'{df.prior_prediction_eur.notna().mean():.1%}')
        c.metric('V1 MAE',euro(df.v1_abs_error_eur.mean()))
        d.metric('V2C hybrid MAE',euro(df.v2_abs_error_eur.mean()))
        st.caption('V2C is a provisional choice after reviewing the retrospective data. No new model fitting.')
        routes = df.route_label.value_counts().rename_axis('Route').reset_index(name='Records')
        st.plotly_chart(px.bar(routes,x='Route',y='Records',color='Route',title='Prediction routing'),use_container_width=True)
        scatter = df.assign(**{'Published (€M)':df[TARGET]/1e6,'V2 hybrid (€M)':df[V2_PRED]/1e6})
        fig = px.scatter(scatter,x='Published (€M)',y='V2 hybrid (€M)',color='route_label',hover_data=['name','valuation_date'],title='All retrospective records')
        lim = max(scatter['Published (€M)'].max(),scatter['V2 hybrid (€M)'].max())
        fig.add_shape(type='line',x0=0,y0=0,x1=lim,y1=lim,line=dict(dash='dash',color='gray'))
        st.plotly_chart(fig,use_container_width=True)
    elif page == 'V2 player explorer':
        query = st.text_input('Search player name',placeholder='Erling Haaland',key='v2_query')
        people = df.drop_duplicates('player_id',keep='last').sort_values('name')
        if query.strip(): people = people[people.name.map(normalized).str.contains(normalized(query.strip()),regex=False)]
        if people.empty: st.info('No player found in the V2 retrospective archive.'); return
        labels = {r.player_id:f'{r.name} · {r.club} · ID {r.player_id}' for r in people.itertuples()}
        pid = st.selectbox('Player',list(labels),format_func=labels.get,key='v2_player')
        hist = df[df.player_id.eq(pid)].sort_values('valuation_date')
        ix = st.selectbox('Valuation date',hist.index[::-1].tolist(),format_func=lambda i:str(hist.loc[i,'valuation_date'].date()),key=f'v2_date_{pid}')
        r = hist.loc[ix]
        st.subheader(str(r['name']))
        st.caption(f"{r.club} · {r.position} · {r.valuation_date.date()} · {r.route_label}")
        a,b,c,d = st.columns(4)
        a.metric('Published value',euro(r[TARGET]))
        b.metric('Previous value',euro(r.prior_prediction_eur))
        c.metric('V1 performance estimate',euro(r.v1_prediction_eur))
        d.metric('V2C hybrid output',euro(r[V2_PRED]))
        e,f,g = st.columns(3)
        e.metric('V1 absolute error',euro(r.v1_abs_error_eur))
        f.metric('V2 hybrid absolute error',euro(r.v2_abs_error_eur))
        g.metric('Predicted change from prior',euro(r[V2_PRED]-r.prior_prediction_eur))
        st.caption('Prior date: '+(str(pd.Timestamp(r.prior_date).date()) if pd.notna(r.prior_date) else 'Unavailable'))
        if r.route=='v1_performance_only': st.info('V2 history-aware prediction unavailable; output is the identical V1 fallback.')
        chart = hist.loc[hist.valuation_date.le(r.valuation_date)].copy()
        for label,col in [('Published (€M)',TARGET),('Previous (€M)','prior_prediction_eur'),('V1 (€M)','v1_prediction_eur'),('V2 hybrid (€M)',V2_PRED)]: chart[label]=chart[col]/1e6
        st.plotly_chart(px.line(chart,x='valuation_date',y=['Published (€M)','Previous (€M)','V1 (€M)','V2 hybrid (€M)'],markers=True,labels={'value':'EUR millions','variable':'Series'}),use_container_width=True)
        st.subheader('Why did V2 predict this value?')
        v2_local_explanation(r)
    elif page == 'V2 compare players':
        lo,hi=df.valuation_date.min().date(),df.valuation_date.max().date()
        cutoff=st.date_input('Historical cutoff',hi,min_value=lo,max_value=hi,key='v2_cutoff')
        max_age=st.slider('Maximum snapshot age (days)',1,365,180,key='v2_max_age')
        latest=latest_as_of(df,cutoff)
        latest['Snapshot age (days)']=(pd.Timestamp(cutoff)-latest.valuation_date).dt.days
        latest=latest[latest['Snapshot age (days)'].le(max_age)].copy()
        labels={r.player_id:f'{r.name} · {r.club} · ID {r.player_id}' for r in latest.sort_values('name').itertuples()}
        selected=st.multiselect('Select up to four players',list(labels),format_func=labels.get,max_selections=4,key='v2_compare')
        latest=latest[latest.player_id.isin(selected)].copy()
        if latest.empty: st.info('Choose players to compare.'); return
        for label,col in [('Published (€M)',TARGET),('Previous (€M)','prior_prediction_eur'),('V1 (€M)','v1_prediction_eur'),('V2 hybrid (€M)',V2_PRED)]: latest[label]=latest[col]/1e6
        st.plotly_chart(px.bar(latest,x='name',y=['Published (€M)','Previous (€M)','V1 (€M)','V2 hybrid (€M)'],barmode='group',hover_data=['valuation_date','route_label']),use_container_width=True)
        table(latest,['name','club','valuation_date','Snapshot age (days)','route_label','Published (€M)','Previous (€M)','V1 (€M)','V2 hybrid (€M)'])
        st.caption('Dates may differ between players. These are archived valuations, not live squad membership or transfer availability.')
    elif page == 'V2 model evaluation':
        st.subheader('Frozen retrospective evaluation')
        report=optional_csv(V2_FROZEN/'retrospective'/'comparison.csv')
        if report is not None:
            cohort=st.selectbox('Evaluation cohort',report.cohort.unique().tolist(),index=report.cohort.unique().tolist().index('all_records') if 'all_records' in report.cohort.values else 0,key='v2_cohort')
            subset=report[report.cohort.eq(cohort)].sort_values('mae_eur_m')
            st.plotly_chart(px.bar(subset,x='mae_eur_m',y='model',orientation='h',labels={'mae_eur_m':'MAE (€M)'}),use_container_width=True)
            st.dataframe(subset,hide_index=True,use_container_width=True)
        else: st.info('Retrospective comparison report missing.')
        for filename,title in [('season_start_comparison.csv','By season'),('position_comparison.csv','By position'),('prior_value_band_comparison.csv','By prior valuation band')]:
            with st.expander(title):
                report=optional_csv(V2_FROZEN/'retrospective'/filename)
                if report is not None: st.dataframe(report,hide_index=True,use_container_width=True)
                else: st.caption('Report unavailable.')
        st.subheader('Global V2 SHAP importance')
        for tier in ('basic','advanced'):
            imp=optional_csv(V2_EXPL/f'{tier}_feature_importance.csv')
            if imp is not None:
                top=imp.nlargest(15,'mean_abs_shap_eur_m').sort_values('mean_abs_shap_eur_m').copy(); top['feature']=top.feature.map(readable)
                st.plotly_chart(px.bar(top,x='mean_abs_shap_eur_m',y='feature',orientation='h',title=tier.title()+' V2C',labels={'mean_abs_shap_eur_m':'Mean absolute SHAP (€M of residual)'}),use_container_width=True)
        st.caption('Global explanations use up to 250 retrospective records per model. Cohorts differ. The V2C dashboard policy was chosen after viewing the retrospective results; prospective evaluation remains pending.')


def app():
    st.set_page_config(page_title='TransferIQ | Football intelligence', page_icon='⚽', layout='wide')
    st.title('⚽ TransferIQ')
    st.caption('Premier League football intelligence  /  Historical research prototype · V1 + V2')
    st.info('Historical data only. No live squad, market price or transfer availability feed. Models are frozen; this dashboard does not retrain them.')
    files = [DATA/'pl_market_value_enriched.csv', MODELS/'validation_basic_full.joblib',
             MODELS/'validation_advanced_common.joblib', MODELS/'transfer_fee_validation.joblib']
    missing = [str(p.relative_to(ROOT)) for p in files if not p.is_file()]
    if missing:
        st.error('Missing project files: ' + ', '.join(missing)); st.stop()
    stamps = [p.stat().st_mtime_ns for p in files]
    try:
        basic, advanced, ratio = load_models(*stamps[1:])
        df = load_predictions(*stamps)
    except Exception as exc:
        st.error(f'Could not load model/data: {exc}'); st.stop()
    contracts = optional_csv(DATA/'pl_contract_status.csv')
    lo, hi = df.valuation_date.min().date(), df.valuation_date.max().date()
    st.sidebar.header('Navigation')
    page = st.sidebar.radio('Section', ['V2 overview','V2 player explorer','V2 compare players','V2 model evaluation','Overview','Player explorer','Compare players','Scouting','Contracts','Model evaluation'])
    st.sidebar.caption(f'Valuation coverage: {lo} → {hi}')
    st.sidebar.caption('Local data · EUR · Frozen models')
    if page.startswith('V2 '):
        v2_page(page, df)
        return
    if page == 'Overview':
        a,b,c,d = st.columns(4)
        a.metric('Valuation records',f'{len(df):,}')
        b.metric('Unique players',f'{df.player_id.nunique():,}')
        c.metric('Advanced coverage',f'{df.advanced_available.mean():.1%}')
        d.metric('Paid-fee multiplier',f'{ratio:.4f}×')
        st.subheader('Explore the historical dataset')
        cutoff = st.date_input('Snapshot cutoff',hi,min_value=lo,max_value=hi)
        latest = latest_as_of(df,cutoff)
        latest['Published value (€M)'] = latest[TARGET]/1e6
        latest['Predicted value (€M)'] = latest.prediction_eur/1e6
        st.plotly_chart(px.scatter(latest,x='Published value (€M)',y='Predicted value (€M)',color='position',hover_data=['name','club','valuation_date'],title='Latest available record per player at the cutoff'),use_container_width=True)
        st.caption('Players may have old snapshots, may have left the league or retired. This is not a current roster.')
    elif page == 'Player explorer':
        query = st.text_input('Search player name',placeholder='e.g. Cole Palmer')
        people = df.drop_duplicates('player_id',keep='last').sort_values('name')
        if query.strip():
            people = people[people.name.map(normalized).str.contains(normalized(query.strip()),regex=False)]
        if people.empty:
            st.warning('No matching player in the historical dataset.'); return
        labels = {r.player_id:f'{r.name} · {r.club} · ID {r.player_id}' for r in people.itertuples()}
        pid = st.selectbox('Player',list(labels),format_func=labels.get)
        history = df[df.player_id.eq(pid)].sort_values('valuation_date')
        selected = st.selectbox('Historical valuation date',history.index[::-1].tolist(),format_func=lambda i:str(history.loc[i,'valuation_date'].date()))
        r = history.loc[selected]
        st.header(str(r['name']))
        st.caption(f"{r['club']} · {r.position} (archived profile) · Age {r.age:.1f} · {r.valuation_date.date()} · {r['split']} split")
        a,b,c = st.columns(3)
        a.metric('Predicted market value',euro(r.prediction_eur))
        b.metric('Published historical value',euro(r[TARGET]))
        c.metric('Prediction − published',euro(r.prediction_gap_eur))
        st.caption(f"Model: {r.model_used}. Performance window: 365 days strictly before this valuation.")
        st.subheader('Valuation history')
        hist = history.loc[history.valuation_date.le(r.valuation_date)].copy()
        hist['Published (€M)'] = hist[TARGET]/1e6; hist['Predicted (€M)'] = hist.prediction_eur/1e6
        st.plotly_chart(px.line(hist,x='valuation_date',y=['Published (€M)','Predicted (€M)'],markers=True,labels={'valuation_date':'Valuation date','value':'EUR millions','variable':'Series'}),use_container_width=True)
        st.subheader('Performance statistics')
        left,right = st.columns(2)
        with left:
            stat_display(r,[('appearances_365d','Appearances'),('minutes_played_365d','Minutes'),('goals_365d','Goals'),('assists_365d','Assists'),('goals_per90','Goals / 90'),('assists_per90','Assists / 90')])
        with right:
            if r.advanced_available:
                stat_display(r,[('opta_passes_365d','Passes'),('opta_successful_passes_365d','Successful passes'),('opta_pass_accuracy_pct','Pass accuracy'),('opta_duels_won_365d','Duels won'),('opta_duel_success_pct','Duel success'),('opta_tackles_365d','Tackles'),('opta_interceptions_365d','Interceptions'),('opta_shots_365d','Shots'),('opta_big_chances_created_365d','Big chances created'),('opta_gk_saves_365d','Goalkeeper saves')])
                st.caption('Advanced counts use usable matched appearances only; sparse-event assumptions apply.')
            else: st.warning('Advanced statistics unavailable; basic-model fallback used.')
        with st.expander('All model input features'):
            fields = ADV_FEATURES if r.advanced_available else BASIC_FEATURES
            st.dataframe(pd.DataFrame({'Feature':list(map(readable,fields)), 'Value':[str(r[f]) if pd.notna(r[f]) else '—' for f in fields]}),hide_index=True,use_container_width=True)
        st.subheader('Conditional transfer fee scenario')
        st.metric('Estimated positive reported fee',euro(fee_estimate(r[TARGET],ratio)))
        st.caption(f'Uses the published value at this snapshot × {ratio:.4f}, not the ML prediction. Illustrates a later positive-fee move within 180 days; no contract adjustment. Paid loans may be present in training.')
        st.subheader('Why this valuation?')
        if st.button('Explain selected prediction with SHAP'):
            try:
                from explain_market_value import explain_pipeline
                fields = ADV_FEATURES if r.advanced_available else BASIC_FEATURES
                model = advanced if r.advanced_available else basic
                with st.spinner('Calculating feature contributions…'), threadpool_limits(limits=2):
                    group, base, pred, raw = explain_pipeline(model, history.loc[[selected],fields])
                contribution = group.iloc[0]
                top = contribution.loc[contribution.abs().nlargest(15).index].sort_values().rename_axis('Feature').reset_index(name='Contribution')
                top['Feature'] = top.Feature.map(readable)
                top['Direction'] = np.where(top.Contribution>=0,'Increases output','Decreases output')
                st.plotly_chart(px.bar(top,x='Contribution',y='Feature',orientation='h',color='Direction',color_discrete_map={'Increases output':'#16a085','Decreases output':'#d65c63'}),use_container_width=True)
                st.caption(f'Base output {base[0]:.4f} + all contributions = {raw[0]:.4f} in log1p(EUR millions). Reconstructed prediction: {euro(pred[0]*1e6)}. Not causal; contributions are not euro amounts.')
            except Exception as exc: st.warning(f'Local explanation unavailable: {exc}')
        if contracts is not None:
            st.subheader('Separate contract audit (not historical to selected valuation)')
            c = contracts[contracts.player_id.eq(pid)]
            if c.empty: st.caption('No audit entry.')
            else:
                x = c.iloc[0]
                st.write(f"Audit reference date: {x.as_of_date} · Status: {x.current_contract_status}")
                st.caption(f"Archived expiry: {x.get('listed_expiry_date','unknown')} · {x.get('snapshot_contract_flag','unknown')}")
                if verified_free(x): st.success('Manually confirmed free agent at audit date: €0 conventional fee. Other signing costs may apply. Evidence not independently checked.')
                else: st.warning('No free-agent override. An expired listed contract alone does not establish free agency.')
    elif page in ['Compare players','Scouting']:
        cutoff = st.date_input('Historical cutoff',hi,min_value=lo,max_value=hi)
        latest = latest_as_of(df,cutoff)
        latest['snapshot_age_days'] = (pd.Timestamp(cutoff)-latest.valuation_date).dt.days
        max_age = st.slider('Maximum snapshot age (days)',1,365,180)
        latest = latest.loc[latest.snapshot_age_days.le(max_age)].copy()
        latest['Published (€M)'] = latest[TARGET]/1e6; latest['Predicted (€M)'] = latest.prediction_eur/1e6
        latest['Model gap (€M)'] = latest.prediction_gap_eur/1e6
        latest['Conditional paid fee (€M)'] = latest[TARGET]*ratio/1e6
        st.caption('Latest records before or on cutoff; dates may differ across players. Not a current squad or list of available players.')
        if page == 'Compare players':
            labels = {r.player_id:f'{r.name} · {r.club} · ID {r.player_id}' for r in latest.sort_values('name').itertuples()}
            selected = st.multiselect('Select up to four players',list(labels),format_func=labels.get,max_selections=4)
            latest = latest[latest.player_id.isin(selected)]
            if latest.empty: st.info('Choose players to compare.'); return
            st.plotly_chart(px.bar(latest,x='name',y=['Published (€M)','Predicted (€M)'],barmode='group',hover_data=['player_id','valuation_date']),use_container_width=True)
        else:
            positions = sorted(latest.position.dropna().unique().tolist())
            selected = st.multiselect('Position',positions,default=positions)
            budget = st.number_input('Maximum conditional paid-move estimate (€M)',min_value=0.,max_value=1000.,value=50.,step=5.)
            advanced_only = st.checkbox('Require advanced statistics')
            latest = latest[latest.position.isin(selected)&latest['Conditional paid fee (€M)'].le(budget)]
            if advanced_only: latest = latest[latest.advanced_available]
            latest = latest.sort_values('Model gap (€M)',ascending=False)
            st.caption('Ranked by predicted minus published value, not proven undervaluation. Budget ignores contract availability, wages and other costs.')
        table(latest,['name','player_id','club','position','valuation_date','snapshot_age_days','Published (€M)','Predicted (€M)','Model gap (€M)','Conditional paid fee (€M)','model_used'])
        if page == 'Compare players':
            table(latest,['name','valuation_date','age','appearances_365d','goals_365d','assists_365d','opta_pass_accuracy_pct','opta_duels_won_365d','opta_tackles_365d','opta_gk_saves_365d'])
    elif page == 'Contracts':
        st.header('Contract snapshot and verification')
        if contracts is None: st.warning('Run src/contract_analyzer.py first.'); return
        st.warning('Archived profile dates are not live contract information. Manual evidence is not independently verified. No automatic free-agent labels.')
        st.caption('Audit reference date(s): '+', '.join(sorted(contracts.as_of_date.dropna().astype(str).unique())))
        cohort = contracts.copy()
        if st.checkbox('Only archived EPL-labelled profiles',value=True): cohort = cohort[flag(cohort.listed_epl_profile)]
        cohort['Free-agent override supported'] = cohort.apply(verified_free,axis=1)
        a,b = st.columns(2); a.metric('Selected profiles',len(cohort)); b.metric('Manually confirmed free agents',int(cohort['Free-agent override supported'].sum()))
        search = st.text_input('Filter names')
        statuses = sorted(cohort.snapshot_contract_flag.dropna().unique())
        status = st.multiselect('Archived expiry flags',statuses,default=statuses)
        cohort = cohort[cohort.snapshot_contract_flag.isin(status)]
        if search: cohort = cohort[cohort.name.map(normalized).str.contains(normalized(search),regex=False)]
        if st.checkbox('Only manually confirmed free agents'): cohort = cohort[cohort['Free-agent override supported']]
        cohort['Conventional fee override (€)'] = np.where(cohort['Free-agent override supported'],0,np.nan)
        table(cohort,['name','current_club_name','listed_expiry_date','listed_days_to_expiry','snapshot_contract_flag','as_of_date','current_contract_status','verified_club_name','verified_expiry_date','Conventional fee override (€)','verification_source_url'],rename={'current_club_name':'Archived club'})
        st.caption('Zero conventional fee does not mean zero signing costs. Blank fee override means unknown/not applicable.')
    else:
        st.header('Frozen model evaluation')
        for title,path in [('Market value — held-out test',RESULTS/'market_value'/'test'/'test_model_comparison.csv'),('Positive reported fee — held-out test',RESULTS/'transfer_fee'/'test'/'test_model_comparison.csv')]:
            st.subheader(title)
            report = optional_csv(path)
            if report is not None: st.dataframe(report,hide_index=True,use_container_width=True)
            else: st.caption('Evaluation report not found.')
        st.caption('Different targets and test cohorts; MAE values are not directly comparable. Fee types and contracts remain unverified.')
        st.subheader('Global feature explanations — validation samples')
        for key in ('advanced_common','basic_full'):
            imp = optional_csv(RESULTS/'explainability'/f'{key}_feature_importance.csv')
            if imp is not None:
                top = imp.head(15).sort_values('mean_abs_grouped_shap').copy(); top['feature'] = top.feature.map(readable)
                st.plotly_chart(px.bar(top,x='mean_abs_grouped_shap',y='feature',orientation='h',title=key,labels={'mean_abs_grouped_shap':'Mean absolute SHAP (log1p EUR millions)','feature':'Feature'}),use_container_width=True)
        st.caption('V1 limitations: historical data, retrospective identity matching, incomplete match coverage, provisional null-event handling, archived positions, missing xG/xA/trophies and historical contracts, no live forecast or transfer availability claim.')


if __name__ == '__main__':
    app()
