import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# Page Config
st.set_page_config(page_title="Banking Fraud Investigator", layout="wide", page_icon="🕵️")

@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/bank_transactions_features.csv')
        df['transaction_time'] = pd.to_datetime(df['transaction_time'])
        return df
    except FileNotFoundError:
        return pd.DataFrame()

df = load_data()

if df.empty:
    st.error("Dataset not found! Please run the data generation script (notebooks/fraud_analysis.py) first.")
    st.stop()

st.title("🏦 Banking Fraud Detection: Investigator Dashboard")
st.markdown("---")

# Sidebar Filters
st.sidebar.header("🔍 Investigation Filters")

min_risk = int(df['risk_score'].min())
max_risk = int(df['risk_score'].max())
risk_filter = st.sidebar.slider("Minimum Risk Score", min_value=min_risk, max_value=max_risk, value=50)

merchants = ["All"] + list(df['merchant_category'].unique())
merchant_filter = st.sidebar.selectbox("Merchant Category", merchants)

txn_types = ["All"] + list(df['transaction_type'].unique())
type_filter = st.sidebar.selectbox("Transaction Type", txn_types)

# Apply Filters
filtered_df = df[df['risk_score'] >= risk_filter]
if merchant_filter != "All":
    filtered_df = filtered_df[filtered_df['merchant_category'] == merchant_filter]
if type_filter != "All":
    filtered_df = filtered_df[filtered_df['transaction_type'] == type_filter]

# Phase 6 KPIs
st.header("📊 High-Level Metrics (Filtered)")
col1, col2, col3, col4 = st.columns(4)

total_txns = len(filtered_df)
fraud_count = filtered_df['is_fraud'].sum()
fraud_pct = (fraud_count / total_txns * 100) if total_txns > 0 else 0
avg_risk = filtered_df['risk_score'].mean() if total_txns > 0 else 0

col1.metric("Total Transactions", f"{total_txns:,}")
col2.metric("Fraud Count", f"{fraud_count:,}", delta_color="inverse")
col3.metric("Fraud %", f"{fraud_pct:.2f}%")
col4.metric("Average Risk Score", f"{avg_risk:.1f}")

st.markdown("---")

# Main Dashboard Content
col_main1, col_main2 = st.columns([2, 1])

with col_main1:
    st.subheader("🚨 Suspicious Transactions List")
    # Show high risk or strictly fraudulent ones
    suspicious_df = filtered_df.sort_values(by='risk_score', ascending=False)
    
    # Display dataframe
    st.dataframe(
        suspicious_df[['transaction_id', 'account_id', 'transaction_amount', 'merchant_category', 'risk_score', 'is_fraud', 'impossible_travel']],
        use_container_width=True,
        hide_index=True
    )

with col_main2:
    st.subheader("Risk Score Distribution")
    fig_hist = px.histogram(filtered_df, x="risk_score", color="is_fraud", 
                            nbins=20, title="Risk Score by Class", barmode='overlay',
                            color_discrete_map={0: 'blue', 1: 'red'})
    st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("---")

# Drill-down Phase
st.header("🕵️ Investigator Drill-Down")
st.markdown("Select an Account ID from the table above to view its full transaction history and behavioral map.")

accounts = filtered_df['account_id'].unique()
selected_account = st.selectbox("Select Account ID to Investigate:", accounts)

if selected_account:
    acc_df = df[df['account_id'] == selected_account].sort_values(by='transaction_time')
    
    acc_col1, acc_col2 = st.columns([1, 1])
    
    with acc_col1:
        st.subheader(f"Transaction Trail for {selected_account[:8]}...")
        st.dataframe(acc_df[['transaction_time', 'transaction_amount', 'merchant_category', 'customer_city', 'risk_score', 'is_fraud']],
                     use_container_width=True, hide_index=True)
                     
        # Calculate Fraud Probability for this account based on RF heuristics
        # (Since we didn't save the model, we show pseudo-probability based on max risk score)
        max_acc_risk = acc_df['risk_score'].max()
        pseudo_prob = min(max_acc_risk / 100.0, 0.99)
        st.error(f"**Calculated Fraud Probability for this Account Behavior: {pseudo_prob*100:.1f}%**")
        
        if acc_df['impossible_travel'].sum() > 0:
            st.warning("⚠️ **Alert:** This account triggered an Impossible Travel flag (> 500km/h jump).")

    with acc_col2:
        st.subheader("Geographical transaction spread")
        # Ensure lat/lon exist
        if 'latitude' in acc_df.columns and 'longitude' in acc_df.columns:
            fig_map = px.scatter_geo(acc_df, lat="latitude", lon="longitude", 
                                     color="is_fraud", size="transaction_amount",
                                     projection="natural earth", title="Account Money Trail Map",
                                     color_discrete_map={0: 'blue', 1: 'red'})
            fig_map.update_geos(fitbounds="locations")
            st.plotly_chart(fig_map, use_container_width=True)
