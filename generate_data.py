"""Step 1: Generate a synthetic healthcare insurance claims dataset.
Run: python generate_data.py
Output: data/insurance_claims.csv
NOTE: This is simulated educational data, not real patient/insurance data.
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
os.makedirs("data", exist_ok=True)

n = 50000
claim_types = ["Inpatient", "Outpatient", "Emergency", "Pharmacy", "Dental"]
providers = [f"PRV{i:03d}" for i in range(1, 81)]
diagnoses = ["D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08"]
members = [f"MBR{i:06d}" for i in range(1, 12001)]

df = pd.DataFrame({
    "claim_id": [f"CLM{i:07d}" for i in range(1, n + 1)],
    "member_id": rng.choice(members, n),
    "provider_id": rng.choice(providers, n),
    "claim_date": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D"),
    "claim_type": rng.choice(claim_types, n, p=[.22, .38, .12, .20, .08]),
    "diagnosis_code": rng.choice(diagnoses, n),
    "patient_age": rng.integers(1, 91, n),
    "length_of_stay": rng.choice([0,1,2,3,4,5,6,7], n, p=[.50,.12,.12,.10,.07,.04,.03,.02]),
    "procedure_count": rng.poisson(1.8, n),
    "medication_count": rng.poisson(2.4, n),
    "billed_amount": np.round(rng.lognormal(8.0, .75, n), 2),
    "approved_amount": 0.0,
    "payment_amount": 0.0,
    "policy_limit": rng.choice([50000, 100000, 200000, 500000], n, p=[.25,.35,.25,.15]),
    "days_to_submit": rng.integers(1, 61, n),
    "prior_claims_90d": rng.poisson(1.3, n),
    "provider_claims_30d": rng.poisson(35, n),
})
# Normal approval/payment behaviour
df["approved_amount"] = np.round(df["billed_amount"] * rng.uniform(.68, .98, n), 2)
df["payment_amount"] = np.round(df["approved_amount"] * rng.uniform(.85, 1.0, n), 2)

# Inject intentionally unusual claims for anomaly-detection demonstration
anomaly_idx = rng.choice(n, size=int(n * .025), replace=False)
df.loc[anomaly_idx, "billed_amount"] *= rng.uniform(4, 12, len(anomaly_idx))
df.loc[anomaly_idx, "approved_amount"] = df.loc[anomaly_idx, "billed_amount"] * rng.uniform(.9, 1.15, len(anomaly_idx))
df.loc[anomaly_idx, "payment_amount"] = df.loc[anomaly_idx, "approved_amount"] * rng.uniform(1.0, 1.3, len(anomaly_idx))
df.loc[anomaly_idx, "prior_claims_90d"] += rng.integers(8, 25, len(anomaly_idx))
df.loc[anomaly_idx, "provider_claims_30d"] += rng.integers(100, 400, len(anomaly_idx))
df.loc[anomaly_idx, "days_to_submit"] = rng.integers(100, 240, len(anomaly_idx))

# A few missing values to demonstrate cleaning
for col in ["diagnosis_code", "length_of_stay", "procedure_count"]:
    miss = rng.choice(n, size=int(n * .005), replace=False)
    df.loc[miss, col] = np.nan

df["claim_date"] = df["claim_date"].dt.strftime("%Y-%m-%d")
df.to_csv("data/insurance_claims.csv", index=False)
print(f"Dataset created: {len(df):,} claims x {len(df.columns)} columns -> data/insurance_claims.csv")
