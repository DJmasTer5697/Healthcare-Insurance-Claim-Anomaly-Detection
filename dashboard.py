"""Step 3: Interactive Streamlit dashboard.
Run: streamlit run dashboard.py
"""
import pandas as pd
import streamlit as st
from utils import load_and_clean, detect_anomalies, summary_by_type

st.set_page_config(page_title="Healthcare Claim Anomaly Detection", page_icon="🏥", layout="wide")

@st.cache_data
def get_results():
    return detect_anomalies(load_and_clean())

df = get_results()
st.title("🏥 Healthcare Insurance Claim Anomaly Detection")
st.caption("Big Data / Data Analytics Mini Project | Synthetic educational claims dataset")

st.sidebar.header("Filters")
types = st.sidebar.multiselect("Claim type", sorted(df.claim_type.unique()), default=sorted(df.claim_type.unique()))
statuses = st.sidebar.multiselect("Claim status", ["Normal", "Anomaly"], default=["Normal", "Anomaly"])
f = df[df.claim_type.isin(types) & df.status.isin(statuses)]
if f.empty:
    st.warning("Select at least one claim type and status.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Claims analysed", f"{len(f):,}")
c2.metric("Anomalies", f"{(f.status == 'Anomaly').sum():,}")
c3.metric("Anomaly rate", f"{(f.status == 'Anomaly').mean()*100:.2f}%")
c4.metric("Total billed amount", f"₹{f.billed_amount.sum():,.0f}")

tab1, tab2, tab3 = st.tabs(["📊 Overview", "🚨 Anomaly investigation", "📁 Data"])
with tab1:
    st.subheader("Monthly claim volume")
    monthly = f.groupby("year_month").size().rename("Claims")
    st.line_chart(monthly)
    st.subheader("Anomalies by claim type")
    st.bar_chart(f[f.status == "Anomaly"].groupby("claim_type").size())
    st.subheader("Claim type summary")
    st.dataframe(summary_by_type(f), use_container_width=True)

with tab2:
    st.subheader("Highest anomaly scores")
    limit = st.slider("Rows to display", 10, 200, 50, 10)
    cols = ["claim_id", "member_id", "provider_id", "claim_date", "claim_type",
            "billed_amount", "approved_amount", "payment_amount", "anomaly_score", "status"]
    st.dataframe(f.sort_values("anomaly_score", ascending=False)[cols].head(limit), use_container_width=True)
    st.caption("Anomaly flags are investigation leads, not proof of fraud. Review claims with authorised staff.")

with tab3:
    st.dataframe(f.head(500), use_container_width=True)
    st.download_button("⬇ Download filtered claims CSV", f.to_csv(index=False), "filtered_claims.csv", "text/csv")
