import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def pth(fname: str) -> str:
    return os.path.join(BASE_DIR, fname)

st.set_page_config(page_title='RCPT and DME Predictor for RAP Concrete', layout='centered')

@st.cache_resource
def load_artifacts():
    feature_cols_local = joblib.load(pth('feature_cols.pkl'))
    ranges_df_local = pd.read_csv(pth('input_feature_ranges.csv'), index_col=0)
    rcpt_model_local = joblib.load(pth('xgb_optuna_rcpt.pkl'))
    params_local = joblib.load(pth('xgb_optuna_params.pkl'))

    dme_model_local = None
    dme_path = pth('xgb_optuna_dme.pkl')
    if os.path.exists(dme_path):
        dme_model_local = joblib.load(dme_path)

    return feature_cols_local, ranges_df_local, rcpt_model_local, dme_model_local, params_local

feature_cols, ranges_df, rcpt_model, dme_model, params = load_artifacts()

# Colored dashboard-like styling
st.markdown(
    """
    <style>
    .j-card {
        padding: 1rem 1.1rem;
        border-radius: 0.85rem;
        border: 1px solid rgba(49, 51, 63, 0.12);
        background: linear-gradient(90deg, rgba(246,248,255,1) 0%, rgba(254,249,255,1) 100%);
        margin-bottom: 0.9rem;
    }
    .metric-wrap {
        border-radius: 0.85rem;
        padding: 0.9rem 1rem;
        border: 1px solid rgba(49, 51, 63, 0.12);
        background: white;
    }
    .metric-title { font-size: 0.95rem; color: rgba(49, 51, 63, 0.7); margin: 0; }
    .metric-value { font-size: 1.6rem; font-weight: 700; margin: 0.15rem 0 0 0; }
    .metric-sub { font-size: 0.85rem; color: rgba(49, 51, 63, 0.65); margin: 0.2rem 0 0 0; }
    .rcpt-accent { background: linear-gradient(135deg, rgba(255,235,238,1) 0%, rgba(255,255,255,1) 70%); }
    .dme-accent  { background: linear-gradient(135deg, rgba(232,245,233,1) 0%, rgba(255,255,255,1) 70%); }
    </style>
    """,
    unsafe_allow_html=True
)

# Header text updates
st.title('RCPT and DME Predictor for RAP Concrete')
st.caption('(XGBoost regressor tuned with Optuna)')

st.markdown('### Input parameters')

# Safe range getter

def rrow(key, field, default_val):
    if key in ranges_df.index and field in ranges_df.columns:
        try:
            return float(ranges_df.loc[key, field])
        except Exception:
            return float(default_val)
    return float(default_val)

col1, col2 = st.columns(2)

with col1:
    c_val = st.number_input('C (kg/m³)', min_value=rrow('C', 'min', 0), max_value=rrow('C', 'max', 2000), value=rrow('C', 'mean', 300), step=1.0)
    fa_val = st.number_input('FA (kg/m³)', min_value=rrow('FA', 'min', 0), max_value=rrow('FA', 'max', 2000), value=rrow('FA', 'mean', 100), step=1.0)
    fa_binder_val = st.number_input('FA/Binder', min_value=rrow('FA/Binder', 'min', 0), max_value=rrow('FA/Binder', 'max', 10), value=rrow('FA/Binder', 'mean', 0.2), step=0.01, format='%.2f')
    a_val = st.number_input('A (kg/m³)', min_value=rrow('A', 'min', 0), max_value=rrow('A', 'max', 2000), value=rrow('A', 'mean', 150), step=1.0)

with col2:
    t_crap_val = st.number_input('T CRAP (kg/m³)', min_value=rrow('T CRAP', 'min', 0), max_value=rrow('T CRAP', 'max', 2000), value=rrow('T CRAP', 'mean', 200), step=1.0)
    ca_val = st.number_input('CA (kg/m³)', min_value=rrow('CA', 'min', 0), max_value=rrow('CA', 'max', 3000), value=rrow('CA', 'mean', 900), step=1.0)
    age_val = st.number_input('Age (days)', min_value=rrow('Age', 'min', 1), max_value=rrow('Age', 'max', 3650), value=rrow('Age', 'mean', 28), step=1.0)

input_dict = {
    'C': c_val,
    'FA': fa_val,
    'FA/Binder': fa_binder_val,
    'A': a_val,
    'T CRAP': t_crap_val,
    'CA': ca_val,
    'Age': age_val
}

X_input = pd.DataFrame([input_dict], columns=feature_cols)

st.markdown('### Preview')
preview_html = (
    "<div class='j-card'>"
    "<b>Mix preview</b><br/>"
    "C: " + format(c_val, '.1f') + " kg/m³ | "
    "FA: " + format(fa_val, '.1f') + " kg/m³ | "
    "A: " + format(a_val, '.1f') + " kg/m³<br/>"
    "T CRAP: " + format(t_crap_val, '.1f') + " kg/m³ | "
    "CA: " + format(ca_val, '.1f') + " kg/m³ | "
    "FA/Binder: " + format(fa_binder_val, '.2f') + " | "
    "Age: " + format(age_val, '.0f') + " days"
    "</div>"
)
st.markdown(preview_html, unsafe_allow_html=True)

st.markdown('### Results')
predict_clicked = st.button('Predict RCPT and DME')

if predict_clicked:
    rcpt_pred = float(rcpt_model.predict(X_input)[0])

    dme_pred = None
    if dme_model is not None:
        dme_pred = float(dme_model.predict(X_input)[0])

    mcol1, mcol2 = st.columns(2)

    with mcol1:
        rcpt_html = (
            "<div class='metric-wrap rcpt-accent'>"
            "<p class='metric-title'>RCPT</p>"
            "<p class='metric-value'>" + format(rcpt_pred, ',.2f') + "</p>"
            "<p class='metric-sub'>Coulombs</p>"
            "</div>"
        )
        st.markdown(rcpt_html, unsafe_allow_html=True)

    with mcol2:
        if dme_pred is None:
            dme_html = (
                "<div class='metric-wrap dme-accent'>"
                "<p class='metric-title'>DME</p>"
                "<p class='metric-value'>Model not loaded</p>"
                "<p class='metric-sub'>Missing xgb_optuna_dme.pkl</p>"
                "</div>"
            )
        else:
            dme_html = (
                "<div class='metric-wrap dme-accent'>"
                "<p class='metric-title'>DME</p>"
                "<p class='metric-value'>" + format(dme_pred, ',.2f') + "</p>"
                "<p class='metric-sub'>Units as in training</p>"
                "</div>"
            )
        st.markdown(dme_html, unsafe_allow_html=True)

    st.markdown('#### Visual summary')
    chart_rows = [{'Metric': 'RCPT', 'Value': rcpt_pred}]
    if dme_pred is not None:
        chart_rows.append({'Metric': 'DME', 'Value': dme_pred})
    chart_df = pd.DataFrame(chart_rows)
    st.bar_chart(chart_df.set_index('Metric'))

    with st.expander('Show input table used for prediction'):
        st.dataframe(X_input, use_container_width=True)

st.markdown('### Model details')
with st.expander('Show Optuna best hyperparameters'):
    st.write(params)
