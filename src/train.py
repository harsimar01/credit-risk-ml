import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import xgboost as xgb


# -----------------------------
# 1. Load Data (ROBUST PATH)
# -----------------------------
def load_data(relative_path):
    base_dir = os.path.dirname(os.path.dirname(__file__))  # project root
    full_path = os.path.join(base_dir, relative_path)

    if not os.path.exists(full_path):
        raise FileNotFoundError(f"File not found at: {full_path}")

    df = pd.read_csv(full_path)
    return df


# -----------------------------
# 2. Preprocessing (FIXED)
# -----------------------------
def preprocess(df):
    # Remove unrealistic values
    df = df[df['person_age'] < 80]
    df = df[df['person_emp_length'] < 60]

    # Drop missing values
    df = df.dropna()

    # Create safe copy
    df = df.copy()

    # Encode categorical variables
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col])

    # 🔥 IMPORTANT FIX: Ensure all columns are numeric
    df = df.apply(pd.to_numeric)

    return df


# -----------------------------
# 3. Split Data
# -----------------------------
def split_data(df):
    X = df.drop("loan_status", axis=1)
    y = df["loan_status"]

    return train_test_split(X, y, test_size=0.2, random_state=42)


# -----------------------------
# 4. Train Models
# -----------------------------
def train_models(X_train, y_train):
    # Scaling for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Logistic Regression
    log_model = LogisticRegression(max_iter=1000, class_weight='balanced')
    log_model.fit(X_train_scaled, y_train)

    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    )
    rf_model.fit(X_train, y_train)

    # XGBoost
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        eval_metric='logloss'
    )
    xgb_model.fit(X_train, y_train)

    return log_model, rf_model, xgb_model, scaler


# -----------------------------
# 5. Evaluate Models
# -----------------------------
def evaluate_models(models, scaler, X_test, y_test):
    log_model, rf_model, xgb_model = models

    # Logistic
    X_test_scaled = scaler.transform(X_test)
    y_prob_log = log_model.predict_proba(X_test_scaled)[:, 1]
    print("Logistic ROC-AUC:", roc_auc_score(y_test, y_prob_log))

    # Random Forest
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]
    print("RF ROC-AUC:", roc_auc_score(y_test, y_prob_rf))

    # XGBoost
    y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]
    print("XGB ROC-AUC:", roc_auc_score(y_test, y_prob_xgb))


# -----------------------------
# 6. Main Pipeline
# -----------------------------
def main():
    # Load data
    df = load_data("data/credit_risk_dataset.csv")

    # Preprocess
    df = preprocess(df)

    # 🔍 DEBUG (optional but good)
    print("\nData types after preprocessing:")
    print(df.dtypes)

    # Split
    X_train, X_test, y_train, y_test = split_data(df)

    # Train
    log_model, rf_model, xgb_model, scaler = train_models(X_train, y_train)

    # Evaluate
    evaluate_models(
        (log_model, rf_model, xgb_model),
        scaler,
        X_test,
        y_test
    )


if __name__ == "__main__":
    main()