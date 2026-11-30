"""Train + evaluate. Run:  python train.py

Time-based split: train on the first 70% of transactions, test on the most
recent 30% (what a real fraud team does; random splits leak the future).
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data import FEATS, load_data, prep

HERE = Path(__file__).parent
OUT = HERE / "models"


def _curve(y, s, k=250):
    p, r, _ = precision_recall_curve(y, s)
    idx = np.unique(np.linspace(0, len(p) - 1, min(k, len(p))).astype(int))
    return {"precision": p[idx].round(4).tolist(), "recall": r[idx].round(4).tolist()}


def main(csv=None):
    OUT.mkdir(exist_ok=True)
    df, source = load_data(csv or HERE / "creditcard.csv")
    df = df.sort_values("Time").reset_index(drop=True)
    cut = int(len(df) * 0.7)
    tr, te = df.iloc[:cut], df.iloc[cut:].copy()
    Xtr, ytr = prep(tr), tr["Class"].values
    Xte, yte = prep(te), te["Class"].values

    pos = max(1, int((ytr == 1).sum()))
    spw = float(np.sqrt((ytr == 0).sum() / pos))  # softened imbalance weight

    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    xgb = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9,
        colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
        n_jobs=-1, random_state=42,
    )
    lr.fit(Xtr, ytr)
    xgb.fit(Xtr, ytr)

    te["score_lr"] = lr.predict_proba(Xte)[:, 1]
    te["score"] = xgb.predict_proba(Xte)[:, 1]

    imp = sorted(zip(FEATS, xgb.feature_importances_.tolist()), key=lambda x: -x[1])
    metrics = {
        "source": source,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "fraud_train": int(ytr.sum()), "fraud_test": int(yte.sum()),
        "never_fraud_accuracy": float(1 - yte.mean()),
        "models": {
            "Logistic Regression": {
                "pr_auc": float(average_precision_score(yte, te["score_lr"])),
                "roc_auc": float(roc_auc_score(yte, te["score_lr"])),
                "curve": _curve(yte, te["score_lr"].values),
            },
            "XGBoost": {
                "pr_auc": float(average_precision_score(yte, te["score"])),
                "roc_auc": float(roc_auc_score(yte, te["score"])),
                "curve": _curve(yte, te["score"].values),
            },
        },
        "importance": [[n, round(v, 5)] for n, v in imp],
    }

    joblib.dump(xgb, OUT / "xgb.joblib")
    (OUT / "metrics.json").write_text(json.dumps(metrics))
    te.to_csv(OUT / "test_scored.csv.gz", index=False)
    return metrics


if __name__ == "__main__":
    m = main()
    print(f"data source: {m['source']}  train={m['n_train']}  test={m['n_test']}  test frauds={m['fraud_test']}")
    for k, v in m["models"].items():
        print(f"{k:22s} PR-AUC={v['pr_auc']:.3f}  ROC-AUC={v['roc_auc']:.3f}")
    print(f"'never fraud' accuracy would be {m['never_fraud_accuracy']:.4f}")
    print("top features:", [n for n, _ in m["importance"][:6]])