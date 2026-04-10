import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder

st.set_page_config(page_title="Freight Carrier Fraud Screener", layout="wide")
st.title("🚛 Double‑Brokering Fraud Risk Checker")

# Load model (train once, then save)
@st.cache_resource
def load_model():
    # Train on full dataset (simulated; in production load saved model)
    df = pd.read_csv('freight_carriers.csv')
    le = LabelEncoder()
    df['email_domain_enc'] = le.fit_transform(df['email_domain'])
    feature_cols = ['mc_age_days', 'power_units', 'email_domain_enc', 'location_consistency',
                    'payment_terms_days', 'complaints_fmcsa', 'load_accept_hour', 'turnaround_hours']
    X = df[feature_cols]
    y = df['is_fraud']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    from xgboost import XGBClassifier
    model = XGBClassifier(scale_pos_weight=len(y[y==0])/len(y[y==1]))
    model.fit(X_scaled, y)
    return model, scaler, le

model, scaler, label_enc = load_model()

st.sidebar.header("Carrier Information")
mc_age = st.sidebar.number_input("MC Age (days)", 0, 5000, 500)
power_units = st.sidebar.selectbox("Power Units", [1,2,3,5,10,20])
email = st.sidebar.selectbox("Email Domain", ['company.com', 'freight.net', 'gmail.com', 'yahoo.com', 'hotmail.com'])
location = st.sidebar.slider("Location Consistency (0-1)", 0.0, 1.0, 0.8)
payment_terms = st.sidebar.selectbox("Payment Terms (days)", [15,30,45,60,1,7])
complaints = st.sidebar.number_input("FMCSA Complaints", 0, 20, 0)
accept_hour = st.sidebar.slider("Typical Load Accept Hour", 0, 23, 14)
turnaround = st.sidebar.slider("Turnaround Hours", 0, 240, 48)

# Encode email
email_enc = label_enc.transform([email])[0]

# Prepare input
input_data = np.array([[mc_age, power_units, email_enc, location, payment_terms, complaints, accept_hour, turnaround]])
input_scaled = scaler.transform(input_data)
prob = model.predict_proba(input_scaled)[0, 1]

st.subheader("Risk Assessment")
col1, col2 = st.columns(2)
col1.metric("Fraud Probability", f"{prob:.1%}")
if prob > 0.3:
    col2.error("⚠️ HIGH RISK – Recommend manual review and load confirmation")
else:
    col2.success("✅ Low Risk – Proceed with standard checks")

st.caption("Model based on XGBoost. Threshold set to 30% for high recall.")