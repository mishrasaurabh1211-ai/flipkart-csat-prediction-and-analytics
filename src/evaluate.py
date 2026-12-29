import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)

MODELS_DIR = Path("models")


def main():
    meta = joblib.load(MODELS_DIR / "meta.joblib")
    model = CatBoostClassifier()
    model.load_model(str(MODELS_DIR / "catboost_csat.cbm"))

    X_test = pd.read_csv(MODELS_DIR / "X_test.csv")
    y_test = pd.read_csv(MODELS_DIR / "y_test.csv").squeeze().astype(int)

    cat_cols = meta["cat_cols"]
    for col in cat_cols:
        X_test[col] = X_test[col].fillna("Unknown").astype(str)

    test_pool = Pool(X_test, cat_features=cat_cols)
    y_pred = model.predict(test_pool).flatten().astype(int)
    y_proba = model.predict_proba(test_pool)

    labels = sorted(meta["classes"])
    accuracy = float(accuracy_score(y_test, y_pred))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    qwk = float(cohen_kappa_score(y_test, y_pred, weights="quadratic"))
    mae = float(mean_absolute_error(y_test, y_pred))

    majority_class = int(y_test.mode()[0])
    baseline_acc = float((y_test == majority_class).mean())

    csat1_idx = labels.index(1)
    y_test_csat1 = (y_test == 1).astype(int)
    csat1_pr_auc = float(average_precision_score(y_test_csat1, y_proba[:, csat1_idx]))

    report = classification_report(
        y_test, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_test, y_pred, labels=labels)

    print("=== EVALUATION ON UNTOUCHED TEST SET (n={:,}) ===".format(len(y_test)))
    print(f"Accuracy          : {accuracy:.4f}  (Majority baseline: {baseline_acc:.4f})")
    print(f"Weighted F1       : {weighted_f1:.4f}")
    print(f"Macro F1          : {macro_f1:.4f}")
    print(f"QWK (Ordinal)     : {qwk:.4f}")
    print(f"MAE (1-5 scale)   : {mae:.4f}")
    print(f"CSAT 1 PR-AUC     : {csat1_pr_auc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))
    print("Confusion Matrix (rows=actual 1..5, cols=predicted 1..5):")
    print(matrix)

    results = {
        "n_test": int(len(y_test)),
        "accuracy": accuracy,
        "baseline_accuracy": baseline_acc,
        "weighted_f1": weighted_f1,
        "macro_f1": macro_f1,
        "qwk": qwk,
        "mae": mae,
        "csat1_pr_auc": csat1_pr_auc,
        "labels": labels,
        "report": report,
        "confusion_matrix": matrix.tolist(),
    }

    out_path = MODELS_DIR / "metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved metrics to  : {out_path}")


if __name__ == "__main__":
    main()
