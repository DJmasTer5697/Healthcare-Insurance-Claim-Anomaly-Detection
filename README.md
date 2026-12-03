# Healthcare Insurance Claim Anomaly Detection
**Data Analytics / Machine Learning Mini Project**

## 1. Problem Statement
Healthcare insurers process many claims. Unusual billed amounts, payment patterns, repeated claims and provider activity can require further review. This project analyses claim records and flags unusual patterns using an unsupervised machine-learning method.

## 2. Objectives
1. Generate and load a structured insurance-claims dataset.
2. Clean missing numeric and categorical values.
3. Create derived features such as approval ratio, payment ratio and billed-to-policy-limit ratio.
4. Detect unusual claims using the Isolation Forest algorithm.
5. Summarise claims by type and month.
6. Display results in an interactive Streamlit dashboard.

## 3. Project Architecture
```text
Synthetic Claims Dataset (data/insurance_claims.csv)
        |
        v
Data Cleaning and Feature Engineering (utils.py)
        |
        v
Isolation Forest Anomaly Detection
        |
        +----> CSV Reports and PNG Charts (output/)
        |
        +----> Streamlit Interactive Dashboard
```

## 4. Dataset Features
- claim_id: unique claim reference
- member_id: synthetic member reference
- provider_id: synthetic provider reference
- claim_date: date of claim
- claim_type: Inpatient, Outpatient, Emergency, Pharmacy or Dental
- diagnosis_code: simulated diagnosis category
- patient_age: patient age in years
- length_of_stay: hospital stay in days
- procedure_count / medication_count: service counts
- billed_amount: amount billed
- approved_amount: amount approved
- payment_amount: amount paid
- policy_limit: policy coverage limit
- days_to_submit: days between service and claim submission
- prior_claims_90d: prior claims in 90 days
- provider_claims_30d: provider's claim volume in 30 days

## 5. Methodology
1. **Data cleaning:** numeric missing values are filled with column medians; categorical missing values with the most frequent value.
2. **Feature engineering:** calculate approval ratio, payment ratio and billed-to-limit ratio.
3. **Anomaly detection:** Isolation Forest is trained on numeric claim features. The configured contamination is 2.5%, so the model flags approximately that proportion as unusual.
4. **Reporting:** export scored claims, anomaly records, monthly summaries and charts.

## 6. How to Run (Windows)
Install Python 3.9 or later. Open Command Prompt in this project folder:
```bash
pip install -r requirements.txt
python generate_data.py
python analysis.py
streamlit run dashboard.py
```
Or double-click `run_all.bat`.

## 7. Output Files
- `output/claims_scored.csv` — all claims with anomaly score and status
- `output/anomaly_claims.csv` — claims flagged for review
- `output/claim_type_summary.csv` — claim type-wise summary
- `output/monthly_claim_summary.csv` — monthly claim counts and billed totals
- `output/monthly_claim_volume.png` — monthly volume chart
- `output/anomalies_by_type.png` — anomaly count by claim type
- `output/anomaly_score_distribution.png` — anomaly score distribution

## 8. Important Note
The included data is **synthetic and created for academic demonstration**. It does not contain real patient information, and anomaly flags do not establish fraud. Real deployment would require authorised, privacy-compliant data, clinical/insurance domain validation, and human review.

## 9. Limitations and Future Scope
- Synthetic data may not represent real insurer claim patterns.
- Isolation Forest flags statistical outliers; it does not prove fraud.
- Future work may compare Local Outlier Factor, One-Class SVM and supervised models using verified labels.
- A production system could add secure data ingestion, audit logs, role-based access and human investigation workflows.

## 10. Viva Questions
**Q1. What is anomaly detection?**  
It is the process of identifying records that differ significantly from common patterns.

**Q2. Why is anomaly detection useful for insurance claims?**  
It can prioritise unusual claims for further review, such as unusually high amounts or uncommon payment patterns.

**Q3. What is Isolation Forest?**  
It is an unsupervised algorithm that isolates observations using random feature splits. Unusual observations are generally isolated in fewer splits.

**Q4. Is this supervised learning?**  
No. The project uses unsupervised anomaly detection because it does not train from confirmed fraud labels.

**Q5. Does an anomaly mean fraud?**  
No. It is only a signal for investigation.

**Q6. How are missing values handled?**  
Numeric fields use median imputation; categorical fields use the mode.

**Q7. What is feature engineering?**  
Creating useful input variables from existing data, such as payment-to-approved ratio.

**Q8. What is the main limitation?**  
The demonstration uses synthetic data and statistical anomalies, not confirmed real fraud cases.
