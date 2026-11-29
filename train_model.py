"""Train and evaluate the PhishGuard URL phishing model.

Dataset: "Web page phishing detection" by A. Hannousse and S. Yahiouche (2021),
Mendeley Data, V3, doi:10.17632/c2gw7fy2j4.3
11,430 URLs, exactly 50% legitimate and 50% phishing. Only the `url` and
`status` columns are used. The 28 features are recomputed from the raw URL by
features.py, the same code the website uses.

Usage:
    python train_model.py              # train, evaluate, save charts to reports/
    python train_model.py --replace    # also overwrite phishguard_url_model.pkl
"""
import argparse
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import extract_features

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "dataset_phishing.csv")
REPORTS = os.path.join(HERE, "reports")
SEED = 42


def load_data():
    df = pd.read_csv(DATA, usecols=["url", "status"])
    df = df.dropna().drop_duplicates(subset="url")
    X = pd.DataFrame([extract_features(u) for u in df["url"]])
    y = (df["status"] == "phishing").astype(int)  # 1 = phishing, 0 = legitimate
    return df, X, y


def scores(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replace", action="store_true",
                    help="overwrite phishguard_url_model.pkl used by the website")
    args = ap.parse_args()
    os.makedirs(REPORTS, exist_ok=True)

    # 1. Data
    df, X, y = load_data()
    columns = list(X.columns)
    print(f"Dataset: {len(df)} URLs ({y.sum()} phishing, {len(y) - y.sum()} legitimate), "
          f"{len(columns)} features")

    # 2. Split: 80% train, 20% test, same class balance in both
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train: {len(X_tr)}  Test: {len(X_te)}")

    # 3. Models. XGBoost is the one the website uses; the other two are baselines.
    models = {
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1,
                                 eval_metric="logloss", random_state=SEED, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    }

    results, probs = {}, {}
    for name, m in models.items():
        t = time.time()
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        results[name] = scores(y_te, pred, prob)
        results[name]["train_seconds"] = round(time.time() - t, 2)
        probs[name] = prob

    comparison = pd.DataFrame(results).T.round(4)
    comparison.to_csv(os.path.join(REPORTS, "model_comparison.csv"))
    print("\nTest-set results (threshold 0.5):\n", comparison.to_string())

    # 4. 5-fold cross-validation of XGBoost on the training set (checks stability)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_acc = cross_val_score(
        XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1,
                      eval_metric="logloss", random_state=SEED, n_jobs=-1),
        X_tr, y_tr, cv=cv, scoring="accuracy")
    print(f"\nXGBoost 5-fold CV accuracy: {cv_acc.mean():.4f} +/- {cv_acc.std():.4f}")

    # 5. Detailed evaluation of XGBoost
    xgb = models["XGBoost"]
    pred = (probs["XGBoost"] >= 0.5).astype(int)
    cm = confusion_matrix(y_te, pred)
    report = classification_report(y_te, pred, target_names=["legitimate", "phishing"], digits=4)
    print("\n" + report)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Legitimate", "Phishing"])
    ax.set_yticks([0, 1], ["Legitimate", "Phishing"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("XGBoost confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    # ROC curves for all three models
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, prob in probs.items():
        fpr, tpr, _ = roc_curve(y_te, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC {results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (test set)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS, "roc_curve.png"), dpi=200)
    plt.close(fig)

    # Feature importance (XGBoost gain)
    imp = pd.Series(xgb.get_booster().get_score(importance_type="gain")).reindex(columns).fillna(0)
    imp = (imp / imp.sum()).sort_values()
    imp.sort_values(ascending=False).round(4).to_csv(os.path.join(REPORTS, "feature_importance.csv"),
                                                     header=["importance"])
    top = imp.tail(15)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top.index, top.values, color="#4f46e5")
    ax.set_xlabel("Share of total gain")
    ax.set_title("Top 15 features (XGBoost)")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS, "feature_importance.png"), dpi=200)
    plt.close(fig)

    # Class balance chart (for the data section of the report)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    counts = df["status"].value_counts().reindex(["legitimate", "phishing"])
    ax.bar(["Legitimate", "Phishing"], counts.values, color=["#16a34a", "#dc2626"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_ylabel("Number of URLs")
    ax.set_title("Class balance")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS, "class_balance.png"), dpi=200)
    plt.close(fig)

    # 6. Save metrics and the model
    summary = {
        "dataset": "Hannousse & Yahiouche (2021), doi:10.17632/c2gw7fy2j4.3",
        "n_urls": int(len(df)), "n_features": len(columns),
        "train_size": int(len(X_tr)), "test_size": int(len(X_te)), "random_state": SEED,
        "test_results": comparison.to_dict(orient="index"),
        "xgboost_cv_accuracy_mean": float(cv_acc.mean()),
        "xgboost_cv_accuracy_std": float(cv_acc.std()),
        "xgboost_confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                     "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }
    with open(os.path.join(REPORTS, "metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(REPORTS, "classification_report.txt"), "w") as fh:
        fh.write(report)

    out = "phishguard_url_model.pkl" if args.replace else "phishguard_url_model_retrained.pkl"
    joblib.dump({"model": xgb, "columns": columns}, os.path.join(HERE, out))
    print(f"\nSaved model to {out} and charts/metrics to reports/")


if __name__ == "__main__":
    main()
