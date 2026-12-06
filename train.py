"""Train Logistic Regression + Random Forest, save the best model and metrics."""
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA = Path("data/hr_attrition_synthetic.csv")
MODEL_OUT = Path("models/attrition_model.joblib")
METRICS_OUT = Path("models/metrics.json")

NUMERIC = ["Age", "Education", "DistanceFromHome", "YearsAtCompany", "YearsInCurrentRole",
           "NumCompaniesWorked", "TrainingTimesLastYear", "JobSatisfaction",
           "EnvironmentSatisfaction", "WorkLifeBalance", "StockOptionLevel",
           "MonthlyIncome", "PerformanceRating"]
CATEGORICAL = ["Gender", "MaritalStatus", "Department", "JobRole", "OverTime", "BusinessTravel"]


def build_pipeline(clf):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("clf", clf)])


def main():
    df = pd.read_csv(DATA)
    X = df[NUMERIC + CATEGORICAL]
    y = (df["Attrition"] == "Yes").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                   class_weight="balanced", random_state=SEED, n_jobs=-1)),
    }

    metrics, fitted = {}, {}
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        pred, prob = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, prob)
        metrics[name] = {
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, prob),
            "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
            "roc_curve": {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()},
        }
        fitted[name] = pipe
        print(f"{name:20s} acc={metrics[name]['accuracy']:.3f}  "
              f"AUC={metrics[name]['roc_auc']:.3f}  recall={metrics[name]['recall']:.3f}")

    best = max(metrics, key=lambda k: metrics[k]["roc_auc"])
    pipe = fitted[best]
    names = NUMERIC + list(pipe.named_steps["prep"].named_transformers_["cat"]
                           .get_feature_names_out(CATEGORICAL))
    clf = pipe.named_steps["clf"]
    imp = clf.feature_importances_ if hasattr(clf, "feature_importances_") else abs(clf.coef_[0])
    top = sorted(zip(names, imp), key=lambda t: -t[1])[:15]
    metrics["_best_model"] = best
    metrics["_feature_importance"] = [[n, float(v)] for n, v in top]

    MODEL_OUT.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_OUT)
    METRICS_OUT.write_text(json.dumps(metrics, indent=2))
    print(f"\nBest model: {best} -> saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
