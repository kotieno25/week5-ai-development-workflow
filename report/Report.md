Assignment: Understanding the AI Development Workflow

Course: AI for Software Engineering

Duration: 7 days

Total Points: 100

Part 1: Short Answer Questions

1) Problem Definition

- Hypothetical problem: Predicting student dropout within the next term.
- Objectives:
  - Identify at-risk students early to trigger interventions.
  - Reduce dropout rate by at least 10% over two terms.
  - Allocate student support resources efficiently.
- Stakeholders: Students; Academic advisors/administration.
- KPI: Term-to-term retention rate (percentage of students who re-enroll next term).

2) Data Collection & Preprocessing

- Data sources: Student Information System (SIS); Learning Management System (LMS) activity logs.
- Potential bias: Socioeconomic and accessibility factors underrepresented, leading to unfair risk predictions for specific groups.
- Preprocessing steps:
  - Handle missing values (impute numerical with median; categorical with most frequent).
  - Normalize/standardize numerical features; one-hot encode categoricals.
  - Remove leakage (exclude post-outcome features) and split by time to avoid future information.

3) Model Development

- Model choice: Gradient Boosting (e.g., XGBoost/LightGBM) or Random Forest for tabular data with non-linearities, robustness to mixed feature types, and strong baseline performance.
- Data split: Train/Validation/Test with temporal split if available (e.g., past terms for train/val; most recent term as test). Otherwise, stratified 70/15/15 split.
- Hyperparameters to tune: Number of trees/estimators (control bias-variance); maximum tree depth (prevent overfitting and capture interactions).

4) Evaluation & Deployment

- Metrics: ROC-AUC (ranking quality for imbalanced data) and PR-AUC/Recall@K (focus on capturing at-risk students under intervention capacity constraints).
- Concept drift: Changes in data distribution after deployment. Monitor via population stability index, data/target drift detectors, periodic recalibration, and scheduled re-training.
- Deployment challenge: Scalability/latency. Solution: Batch scoring nightly, cache features, and use lightweight inference service with autoscaling.

Part 2: Case Study Application — Hospital Readmission

Problem Scope

- Problem: Predict 30-day hospital readmission risk at discharge time.
- Objectives:
  - Flag high-risk patients for follow-up care planning.
  - Reduce readmission rate while maintaining care quality.
  - Support resource allocation (care managers, home visits).
- Stakeholders: Patients; Clinicians; Care management; Compliance officers; Hospital administration.

Data Strategy

- Data sources: Electronic Health Records (diagnoses, procedures, labs, vitals, medications), demographics, prior admissions, social determinants of health; optionally claims data.
- Ethical concerns:
  - Patient privacy and consent; strict PHI handling and minimization.
  - Bias reinforcement (e.g., historical under-service of certain groups) leading to unequal care.
- Preprocessing pipeline:
  - De-identification and PHI minimization.
  - Join encounters into patient-level features (e.g., last 12 months utilization).
  - Feature engineering: comorbidity indices (Charlson), rolling counts of admissions/ED visits, medication classes, abnormal lab flags, age bands, length-of-stay.
  - Handle missingness: median imputation for continuous labs/vitals; category for unknowns.
  - Scaling of continuous variables; one-hot encoding of categorical.
  - Train/val/test split by discharge date to prevent leakage.

Model Development

- Model: Regularized Logistic Regression or Gradient Boosted Trees. Start with Logistic Regression for interpretability and calibration; compare to XGBoost/Random Forest for accuracy.
- Hypothetical confusion matrix (test set):

|            | Pred: No | Pred: Yes |
|------------|----------|-----------|
| Actual: No |   820    |    80     |
| Actual: Yes|   90     |   210     |

- Precision = 210 / (210 + 80) ≈ 0.724; Recall = 210 / (210 + 90) ≈ 0.700.

Deployment

- Integration steps:
  - Expose a hospital-internal inference API or batch job triggered at discharge.
  - Implement a Feature Store or nightly batch features from EHR extracts.
  - Secure service with network controls; log inferences and explanations.
  - Add clinician UI in EHR to surface risk score and key drivers.
- Compliance (HIPAA):
  - Role-based access; least privilege; audit logs.
  - Encrypt data in transit (TLS) and at rest; segregated environments.
  - Business Associate Agreements with vendors; documented risk assessments.
  - Data retention policies and de-identification for analytics.

Optimization

- Overfitting mitigation: Cross-validation with early stopping; regularization; feature selection; increase training data; stronger validation via temporal splits.

Part 3: Critical Thinking

Ethics & Bias

- Biased training data can under-prioritize care for historically underserved groups, increasing adverse outcomes and widening disparities.
- Mitigation: Bias-aware evaluation (stratified metrics), reweighting or resampling, fairness-constrained learning, and ongoing monitoring with governance oversight.

Trade-offs

- Interpretability vs. accuracy: In healthcare, clinician trust and accountability often favor interpretable models unless accuracy gains are clinically significant and supported by explanations.
- Limited compute: Prefer simpler, calibrated models (Logistic Regression) or smaller tree ensembles; batch inference over real-time when feasible.

Part 4: Reflection & Workflow Diagram

Reflection

- Most challenging: Designing leakage-free features and validation under temporal dynamics.
- Improvements with more time: Larger external validation, clinician-in-the-loop evaluation, prospective pilot, and robust MLOps for drift detection.

Diagram

- See `diagram/workflow.mmd` (Mermaid flowchart of the AI Development Workflow).

References (examples)

- CRISP-DM methodology; scikit-learn documentation; relevant healthcare ML fairness literature.


