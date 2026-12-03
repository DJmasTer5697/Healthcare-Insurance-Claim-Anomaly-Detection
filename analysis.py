"""Step 2: Run the complete claim analytics and save CSV/PNG outputs."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from utils import load_and_clean, detect_anomalies, summary_by_type

os.makedirs("output", exist_ok=True)
df = load_and_clean()
result = detect_anomalies(df)
print(f"Claims processed: {len(result):,}")
print("\n=== Claim type summary ===")
summary = summary_by_type(result)
print(summary)
summary.to_csv("output/claim_type_summary.csv")

print("\n=== Anomaly results ===")
anomalies = result[result.status == "Anomaly"]
print(f"Anomalous claims identified: {len(anomalies):,}")
anomalies.head(1000).to_csv("output/anomaly_claims.csv", index=False)
result.to_csv("output/claims_scored.csv", index=False)

monthly = result.groupby("year_month").agg(
    total_claims=("claim_id", "count"),
    anomaly_count=("status", lambda s: (s == "Anomaly").sum()),
    billed_amount=("billed_amount", "sum")
).reset_index()
monthly.to_csv("output/monthly_claim_summary.csv", index=False)

plt.figure(figsize=(10,4))
plt.plot(monthly["year_month"], monthly["total_claims"], label="Claims")
plt.xticks(rotation=60, ha="right")
plt.title("Monthly Insurance Claim Volume")
plt.xlabel("Month"); plt.ylabel("Number of claims"); plt.grid(alpha=.25); plt.tight_layout()
plt.savefig("output/monthly_claim_volume.png", dpi=130); plt.close()

plt.figure(figsize=(8,4))
summary["anomaly_count"].plot(kind="bar", title="Anomalous Claims by Claim Type")
plt.ylabel("Anomaly count"); plt.tight_layout()
plt.savefig("output/anomalies_by_type.png", dpi=130); plt.close()

plt.figure(figsize=(8,4))
plt.hist(result["anomaly_score"], bins=45)
plt.title("Distribution of Anomaly Scores")
plt.xlabel("Anomaly score (higher = more unusual)"); plt.ylabel("Claims")
plt.tight_layout(); plt.savefig("output/anomaly_score_distribution.png", dpi=130); plt.close()

print("\nOutputs saved in /output")
