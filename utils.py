"""Core data cleaning, feature engineering and anomaly detection functions."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

NUMERIC_FEATURES = [
    "patient_age", "length_of_stay", "procedure_count", "medication_count",
    "billed_amount", "approved_amount", "payment_amount", "policy_limit",
    "days_to_submit", "prior_claims_90d", "provider_claims_30d",
    "approval_ratio", "payment_ratio", "billed_to_limit_ratio"
]

def load_and_clean(path="data/insurance_claims.csv"):
    df = pd.read_csv(path, parse_dates=["claim_date"])
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])
    df["approval_ratio"] = df["approved_amount"] / df["billed_amount"].replace(0, np.nan)
    df["payment_ratio"] = df["payment_amount"] / df["approved_amount"].replace(0, np.nan)
    df["billed_to_limit_ratio"] = df["billed_amount"] / df["policy_limit"].replace(0, np.nan)
    df[["approval_ratio", "payment_ratio", "billed_to_limit_ratio"]] = (
        df[["approval_ratio", "payment_ratio", "billed_to_limit_ratio"]].replace([np.inf, -np.inf], np.nan).fillna(0)
    )
    df["year_month"] = df["claim_date"].dt.to_period("M").astype(str)
    return df

def detect_anomalies(df, contamination=0.025):
    """Isolation Forest: lower decision score indicates more unusual claims."""
    d = df.copy()
    features = d[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median())
    model = IsolationForest(
        n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1
    )
    d["anomaly_label"] = model.fit_predict(features)
    d["anomaly_score"] = -model.decision_function(features)
    d["status"] = d["anomaly_label"].map({1: "Normal", -1: "Anomaly"})
    return d.sort_values("anomaly_score", ascending=False)

def summary_by_type(df):
    return df.groupby("claim_type").agg(
        total_claims=("claim_id", "count"),
        total_billed=("billed_amount", "sum"),
        average_billed=("billed_amount", "mean"),
        anomaly_count=("status", lambda s: (s == "Anomaly").sum())
    ).round(2).sort_values("total_billed", ascending=False)
