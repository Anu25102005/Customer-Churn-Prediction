"""
Customer Churn Prediction System - Training Pipeline
Steps: load -> clean -> EDA -> preprocess -> train 3 models -> evaluate -> save best.
Run:  python train.py
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
DATA_PATH = Path("data/Telco-Customer-Churn.csv")
OUT_DIR, MODEL_DIR = Path("outputs"), Path("models")
OUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


# ---------- 1. Load and clean ----------
def load_and_clean(path):
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    df = df.drop(columns=["customerID"])
    # TotalCharges has blank strings for brand-new customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    print(f"Missing values after cleaning: {int(df.isna().sum().sum())}")
    print(f"Churn rate: {df['Churn'].mean():.1%}")
    return df


# ---------- 2. Exploratory data analysis ----------
def run_eda(df):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(x="Churn", data=df, palette=["#2a9d8f", "#e76f51"], ax=ax)
    ax.set_xticklabels(["Stayed", "Churned"])
    ax.set_title("Churn Distribution")
    fig.tight_layout(); fig.savefig(OUT_DIR / "eda_churn_distribution.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    rate = df.groupby("Contract")["Churn"].mean().mul(100)
    sns.barplot(x=rate.index, y=rate.values, palette="viridis", ax=ax)
    ax.set_ylabel("Churn rate (%)"); ax.set_title("Churn Rate by Contract Type")
    fig.tight_layout(); fig.savefig(OUT_DIR / "eda_churn_by_contract.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=30, multiple="stack",
                 palette=["#2a9d8f", "#e76f51"], ax=ax)
    ax.set_title("Tenure vs Churn")
    fig.tight_layout(); fig.savefig(OUT_DIR / "eda_tenure.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(x="Churn", y="MonthlyCharges", data=df, palette=["#2a9d8f", "#e76f51"], ax=ax)
    ax.set_xticklabels(["Stayed", "Churned"]); ax.set_title("Monthly Charges vs Churn")
    fig.tight_layout(); fig.savefig(OUT_DIR / "eda_monthly_charges.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    num = df[["tenure", "MonthlyCharges", "TotalCharges", "Churn"]].corr()
    sns.heatmap(num, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout(); fig.savefig(OUT_DIR / "eda_correlation.png", dpi=150); plt.close(fig)
    print("EDA charts saved to outputs/")


# ---------- 3. Models ----------
def build_models(preprocessor):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, eval_metric="logloss", random_state=RANDOM_STATE)
    return {name: Pipeline([("prep", preprocessor), ("model", m)]) for name, m in models.items()}


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Dataset not found at {DATA_PATH}. Download the Kaggle "
                         "'Telco Customer Churn' CSV and place it in the data/ folder.")
    df = load_and_clean(DATA_PATH)
    run_eda(df)

    X, y = df.drop(columns=["Churn"]), df["Churn"]
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    pipelines = build_models(preprocessor)

    results, fitted, probs = [], {}, {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        fitted[name], probs[name] = pipe, proba
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1-Score": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba),
        })
        print(f"{name:20s} F1={results[-1]['F1-Score']:.3f}  AUC={results[-1]['ROC-AUC']:.3f}")

    res = pd.DataFrame(results).round(4)
    res.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    print("\n", res.to_string(index=False))

    # Best model by ROC-AUC
    best_name = res.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
    best = fitted[best_name]
    print(f"\nBest model: {best_name}")

    # Confusion matrix of best model
    cm = confusion_matrix(y_test, best.predict(X_test))
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion Matrix - {best_name}")
    fig.tight_layout(); fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)

    # ROC curves of all models
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--"); ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT_DIR / "roc_curves.png", dpi=150); plt.close(fig)

    # Feature importance from Random Forest
    rf = fitted["Random Forest"]
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False).head(12)
    imp.index = [i.split("__", 1)[-1] for i in imp.index]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=imp.values, y=imp.index, palette="magma", ax=ax)
    ax.set_title("Top 12 Features Driving Churn (Random Forest)"); ax.set_xlabel("Importance")
    fig.tight_layout(); fig.savefig(OUT_DIR / "feature_importance.png", dpi=150); plt.close(fig)

    # Save model + schema for the app
    joblib.dump(best, MODEL_DIR / "churn_model.joblib")
    schema = {
        "best_model": best_name,
        "categorical": {c: sorted(X[c].unique().tolist()) for c in cat_cols},
        "numeric": {c: [float(X[c].min()), float(X[c].max()), float(X[c].median())] for c in num_cols},
        "columns": X.columns.tolist(),
    }
    (MODEL_DIR / "schema.json").write_text(json.dumps(schema, indent=2))
    print("Saved model to models/ and charts to outputs/. Now run: streamlit run app.py")


if __name__ == "__main__":
    main()