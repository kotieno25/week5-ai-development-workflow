import os
import json
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


@dataclass
class DatasetConfig:
    num_samples: int = 5000
    random_state: int = 42


def generate_synthetic_readmission_data(config: DatasetConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_state)

    age = rng.integers(18, 90, size=config.num_samples)
    length_of_stay = rng.integers(1, 21, size=config.num_samples)
    prior_admissions = rng.poisson(0.8, size=config.num_samples)
    ed_visits_12m = rng.poisson(1.2, size=config.num_samples)
    comorbidity_index = rng.normal(2.0, 1.0, size=config.num_samples).clip(0)
    had_complication = rng.binomial(1, 0.25, size=config.num_samples)
    discharge_disposition = rng.choice(
        ["home", "home_health", "snf", "rehab"], size=config.num_samples, p=[0.6, 0.2, 0.15, 0.05]
    )
    payer = rng.choice(["medicare", "medicaid", "private", "self_pay"], size=config.num_samples, p=[0.45, 0.2, 0.3, 0.05])
    high_risk_meds = rng.binomial(1, 0.3, size=config.num_samples)

    # Base log-odds combining risk factors
    log_odds = (
        -3.0
        + 0.02 * (age - 50)
        + 0.08 * (length_of_stay - 3)
        + 0.35 * prior_admissions
        + 0.25 * ed_visits_12m
        + 0.4 * comorbidity_index
        + 0.6 * had_complication
        + 0.3 * high_risk_meds
    )
    # Disposition and payer effects
    disp_effect = {
        "home": 0.0,
        "home_health": 0.25,
        "snf": 0.5,
        "rehab": 0.2,
    }
    payer_effect = {"medicare": 0.2, "medicaid": 0.15, "private": -0.05, "self_pay": 0.1}
    for i in range(config.num_samples):
        log_odds[i] += disp_effect[discharge_disposition[i]] + payer_effect[payer[i]]

    probs = 1 / (1 + np.exp(-log_odds))
    readmit_30d = rng.binomial(1, probs)

    df = pd.DataFrame(
        {
            "age": age,
            "length_of_stay": length_of_stay,
            "prior_admissions": prior_admissions,
            "ed_visits_12m": ed_visits_12m,
            "comorbidity_index": comorbidity_index,
            "had_complication": had_complication,
            "discharge_disposition": discharge_disposition,
            "payer": payer,
            "high_risk_meds": high_risk_meds,
            "readmit_30d": readmit_30d,
        }
    )

    # Introduce some missingness
    mask = np.random.default_rng(config.random_state + 1).random(df.shape) < 0.02
    df_where = df.copy()
    df = df.mask(mask)
    df["readmit_30d"] = df_where["readmit_30d"]  # do not allow missing targets
    return df


def build_pipeline(df: pd.DataFrame) -> Tuple[Pipeline, list, list]:
    target = "readmit_30d"
    X = df.drop(columns=[target])
    y = df[target]

    numeric_features = [
        "age",
        "length_of_stay",
        "prior_admissions",
        "ed_visits_12m",
        "comorbidity_index",
    ]
    binary_features = ["had_complication", "high_risk_meds"]
    categorical_features = ["discharge_disposition", "payer"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("bin", binary_transformer, binary_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = LogisticRegression(max_iter=200, solver="lbfgs")
    clf = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    return clf, X.columns.tolist(), [target]


def ensure_outputs_dir() -> str:
    out_dir = os.path.join("outputs")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def main() -> None:
    config = DatasetConfig()
    df = generate_synthetic_readmission_data(config)

    clf, feature_cols, target_cols = build_pipeline(df)

    X = df[feature_cols]
    y = df[target_cols[0]]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    out_dir = ensure_outputs_dir()

    # Save metrics
    metrics = {
        "precision": float(precision),
        "recall": float(recall),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Plot confusion matrix
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    plt.title("Confusion Matrix (Test)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    # Print to console
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("ROC-AUC:", round(roc_auc, 3))
    print("Confusion Matrix:\n", cm)


if __name__ == "__main__":
    main()


