"""
ChurnIQ - Customer Churn Prediction System (Professional Streamlit Dashboard)
Run:  streamlit run app.py   (after python train.py)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ChurnIQ | Customer Churn Prediction", page_icon="📉", layout="wide")

MODEL_PATH = Path("models/churn_model.joblib")
SCHEMA_PATH = Path("models/schema.json")
OUT = Path("outputs")

CSS = """
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.hero {background: linear-gradient(135deg,#0f2027 0%,#203a43 50%,#2c5364 100%);
       padding: 28px 34px; border-radius: 18px; color: #fff; margin-bottom: 22px;}
.hero h1 {margin: 0; font-size: 2.1rem; color: #fff; letter-spacing: .5px;}
.hero p {margin: 8px 0 0; color: #cfe3ea; font-size: .98rem;}
.pill {display:inline-block; background: rgba(255,255,255,.14); border-radius: 20px;
       padding: 4px 14px; font-size: .8rem; margin-top: 12px; margin-right: 8px; color:#fff;}
.kpi {background:#fff; border:1px solid #e6eaf0; border-radius:14px; padding:16px 18px;
      box-shadow:0 2px 10px rgba(16,24,40,.06);}
.kpi .l {font-size:.74rem; color:#667085; text-transform:uppercase; letter-spacing:.07em;}
.kpi .v {font-size:1.7rem; font-weight:700; color:#101828; margin-top:2px;}
.panel {background:#fff; border:1px solid #e6eaf0; border-radius:16px; padding:22px;
        box-shadow:0 2px 10px rgba(16,24,40,.06); color:#101828;}
.panel h3 {margin:0 0 6px; font-size:1.1rem; color:#101828;}
.badge {display:inline-block; padding:6px 18px; border-radius:20px; font-weight:700;
        font-size:.95rem; color:#fff;}
.rec {background:#f8fafc; border-left:4px solid #2c5364; padding:10px 14px;
      border-radius:8px; margin-bottom:8px; color:#1d2939; font-size:.92rem;}
.sum {display:flex; justify-content:space-between; padding:6px 0;
      border-bottom:1px solid #eef0f3; color:#344054; font-size:.9rem;}
.sec {font-weight:700; color:#203a43; margin: 10px 0 2px; font-size:1rem;}
div[data-testid="stForm"] {border:1px solid #e6eaf0; border-radius:16px; padding:22px;
                           box-shadow:0 2px 10px rgba(16,24,40,.06);}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load():
    return joblib.load(MODEL_PATH), json.loads(SCHEMA_PATH.read_text())


model, schema = load()
cats, nums = schema["categorical"], schema["numeric"]

LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Has partner",
    "Dependents": "Has dependents", "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract type", "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
}
GROUPS = {
    "👤 Customer profile": ["gender", "SeniorCitizen", "Partner", "Dependents"],
    "📞 Subscribed services": ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                              "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"],
    "💳 Contract & billing": ["Contract", "PaperlessBilling", "PaymentMethod"],
}
used = {f for fs in GROUPS.values() for f in fs}
extras = [c for c in cats if c not in used]
if extras:
    GROUPS["⚙️ Other"] = extras


def recommend(row, prob):
    tips = []
    if row.get("Contract") == "Month-to-month":
        tips.append("Offer a discount for switching to a 1-year or 2-year contract.")
    if row["tenure"] < 12:
        tips.append("New customer: run an onboarding call and a welcome offer.")
    if row.get("InternetService") == "Fiber optic" and row["MonthlyCharges"] > 80:
        tips.append("High fiber bill: offer a loyalty price or a bundled plan.")
    if row.get("TechSupport") == "No":
        tips.append("Provide free tech support for a few months.")
    if row.get("OnlineSecurity") == "No":
        tips.append("Offer a free trial of online security add-on.")
    if row.get("PaymentMethod") == "Electronic check":
        tips.append("Encourage auto-pay with a small incentive.")
    if not tips and prob >= 0.5:
        tips.append("Assign a retention agent to contact this customer.")
    return tips or ["No action needed. Customer looks stable."]


def gauge(prob, color):
    arc = 251.33
    return (
        '<svg viewBox="0 0 200 125" width="100%">'
        '<path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="#e5e7eb" stroke-width="16" stroke-linecap="round"/>'
        f'<path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="{color}" stroke-width="16" '
        f'stroke-linecap="round" stroke-dasharray="{arc * prob:.1f} {arc}"/>'
        f'<text x="100" y="90" text-anchor="middle" font-size="30" font-weight="700" fill="#101828">{prob:.0%}</text>'
        '<text x="100" y="112" text-anchor="middle" font-size="9" fill="#667085">CHURN PROBABILITY</text>'
        '</svg>'
    )


# ---------------- Header ----------------
st.markdown(
    f"""<div class="hero"><h1>📉 ChurnIQ · Customer Churn Prediction</h1>
<p>Machine-learning system that predicts which telecom customers are likely to leave and recommends retention actions.</p>
<span class="pill">Model: {schema['best_model']}</span><span class="pill">Dataset: Telco Customer Churn</span>
<span class="pill">Scikit-learn · XGBoost · Streamlit</span></div>""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Model Performance", "ℹ️ About"])

# ---------------- Predict ----------------
with tab1:
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.form("customer_form"):
            row = {}
            for title, fields in GROUPS.items():
                st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)
                cols = st.columns(3)
                for i, f in enumerate(fields):
                    row[f] = cols[i % 3].selectbox(LABELS.get(f, f), cats[f], key=f)
            st.markdown('<div class="sec">💰 Tenure & charges</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            row["tenure"] = c1.slider("Tenure (months)", int(nums["tenure"][0]), int(nums["tenure"][1]), 12)
            row["MonthlyCharges"] = c2.number_input(
                "Monthly charges ($)", min_value=float(nums["MonthlyCharges"][0]),
                max_value=float(nums["MonthlyCharges"][1]) * 1.5, value=float(round(nums["MonthlyCharges"][2], 2)), step=1.0)
            row["TotalCharges"] = round(row["tenure"] * row["MonthlyCharges"], 2)
            for k, (lo, hi, med) in nums.items():
                row.setdefault(k, med)
            st.caption(f"Total charges (auto-calculated): ${row['TotalCharges']:,.2f}")
            submitted = st.form_submit_button("🔍 Predict churn risk", type="primary", width="stretch")

    if submitted:
        df = pd.DataFrame([row])[schema["columns"]]
        st.session_state["result"] = {"prob": float(model.predict_proba(df)[0, 1]), "row": dict(row)}

    with right:
        res = st.session_state.get("result")
        if not res:
            st.markdown(
                '<div class="panel"><h3>Prediction result</h3>'
                '<p style="color:#667085">Fill in the customer details and click <b>Predict churn risk</b> '
                'to see the churn probability, risk level and recommended retention actions.</p></div>',
                unsafe_allow_html=True)
        else:
            prob, r = res["prob"], res["row"]
            level, color = (("HIGH RISK", "#d92d20") if prob >= 0.6 else
                            ("MEDIUM RISK", "#f79009") if prob >= 0.35 else ("LOW RISK", "#12b76a"))
            st.markdown(
                f'<div class="panel"><h3>Prediction result</h3>{gauge(prob, color)}'
                f'<div style="text-align:center;margin:4px 0 14px"><span class="badge" style="background:{color}">{level}</span></div>'
                f'<div class="sum"><span>Contract</span><b>{r.get("Contract", "-")}</b></div>'
                f'<div class="sum"><span>Tenure</span><b>{r["tenure"]} months</b></div>'
                f'<div class="sum"><span>Monthly charges</span><b>${r["MonthlyCharges"]:,.2f}</b></div>'
                f'<div class="sum"><span>Total charges</span><b>${r["TotalCharges"]:,.2f}</b></div></div>',
                unsafe_allow_html=True)
            st.markdown("#### Retention recommendations")
            for t in recommend(r, prob):
                st.markdown(f'<div class="rec">✔ {t}</div>', unsafe_allow_html=True)

# ---------------- Model performance ----------------
with tab2:
    cmp_path = OUT / "model_comparison.csv"
    if cmp_path.exists():
        cmp_df = pd.read_csv(cmp_path)
        best = cmp_df[cmp_df["Model"] == schema["best_model"]].iloc[0]
        k = st.columns(4)
        for col, (lbl, val) in zip(k, [("Best model", schema["best_model"]), ("Accuracy", f"{best['Accuracy']:.1%}"),
                                       ("Recall", f"{best['Recall']:.1%}"), ("ROC-AUC", f"{best['ROC-AUC']:.3f}")]):
            col.markdown(f'<div class="kpi"><div class="l">{lbl}</div><div class="v">{val}</div></div>',
                         unsafe_allow_html=True)
        st.markdown("#### Model comparison")
        st.dataframe(cmp_df, width="stretch", hide_index=True)
    st.markdown("#### Evaluation charts")
    charts = [("confusion_matrix.png", "Confusion matrix"), ("roc_curves.png", "ROC curves"),
              ("feature_importance.png", "Top features driving churn"), ("eda_churn_by_contract.png", "Churn rate by contract"),
              ("eda_tenure.png", "Tenure vs churn"), ("eda_churn_distribution.png", "Churn distribution")]
    cols = st.columns(2)
    for i, (f, cap) in enumerate(charts):
        if (OUT / f).exists():
            cols[i % 2].image(str(OUT / f), caption=cap, width="stretch")

# ---------------- About ----------------
with tab3:
    st.markdown("""
**Objective:** predict whether a telecom customer will churn so the business can act before the customer leaves.

**Pipeline:** data cleaning → exploratory analysis → one-hot encoding + scaling → training of Logistic Regression,
Random Forest and XGBoost → evaluation (accuracy, precision, recall, F1, ROC-AUC) → best model deployed in this app.

**Why recall and ROC-AUC matter:** missing a customer who is about to leave costs more than a false alarm,
so the best model is selected by ROC-AUC and class imbalance is handled with class weights.

**Tech stack:** Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Streamlit.
""")