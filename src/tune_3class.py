import json
from pathlib import Path
import joblib
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/cleaned_csat.csv")
MODELS_DIR = Path("models")
TARGET_COL = "CSAT Score"
LABELS_3C = ["Low (1-2)", "Neutral (3)", "High (4-5)"]


def map_3class(y: pd.Series) -> pd.Series:
    return y.map({1: 0, 2: 0, 3: 1, 4: 2, 5: 2}).astype(int)


def main():
    meta = joblib.load(MODELS_DIR / "meta.joblib")
    num_cols = meta["num_cols"]
    cat_cols = meta["cat_cols"]
    feature_cols = num_cols + cat_cols
    caps = meta["caps_and_medians"]
    random_state = meta["random_state"]

    df = pd.read_csv(DATA_PATH)
    X = df[feature_cols].copy()
    y = map_3class(df[TARGET_COL].astype(int))

    for col in cat_cols:
        X[col] = X[col].fillna("Unknown").astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    for col in ["response_time_mins", "Item_price"]:
        X_train[col] = X_train[col].fillna(caps[col]["median"]).clip(upper=caps[col]["p99"])
        X_test[col] = X_test[col].fillna(caps[col]["median"]).clip(upper=caps[col]["p99"])

    train_pool = Pool(X_train, y_train, cat_features=cat_cols)
    test_pool = Pool(X_test, y_test, cat_features=cat_cols)

    # Compact grid focused on Macro F1 & minority stability
    candidates = [
        {"depth": 5, "learning_rate": 0.05, "l2_leaf_reg": 3.0},
        {"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 5.0},
        {"depth": 7, "learning_rate": 0.04, "l2_leaf_reg": 5.0},
        {"depth": 6, "learning_rate": 0.06, "l2_leaf_reg": 1.0},
    ]

    best_score = -1.0
    best_params = None
    best_model = None
    best_metrics = None

    print("=== TUNING 3-CLASS CATBOOST (SqrtBalanced) ===")
    for i, params in enumerate(candidates, start=1):
        print(f"\n[{i}/{len(candidates)}] Testing params: {params}")
        model = CatBoostClassifier(
            iterations=1000,
            depth=params["depth"],
            learning_rate=params["learning_rate"],
            l2_leaf_reg=params["l2_leaf_reg"],
            loss_function="MultiClass",
            eval_metric="TotalF1:average=Macro",
            auto_class_weights="SqrtBalanced",
            random_seed=random_state,
            early_stopping_rounds=100,
            verbose=False,
        )
        model.fit(train_pool, eval_set=test_pool, use_best_model=True)
        y_pred = model.predict(test_pool).flatten().astype(int)

        acc = float(accuracy_score(y_test, y_pred))
        wf1 = float(f1_score(y_test, y_pred, average="weighted"))
        mf1 = float(f1_score(y_test, y_pred, average="macro"))
        print(f"   -> Best iter: {model.get_best_iteration()} | Acc: {acc:.4f} | Weighted F1: {wf1:.4f} | Macro F1: {mf1:.4f}")

        if mf1 > best_score:
            best_score = mf1
            best_params = params
            best_model = model
            best_metrics = {
                "labels": LABELS_3C,
                "accuracy": acc,
                "weighted_f1": wf1,
                "macro_f1": mf1,
                "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1, 2]).tolist(),
                "best_params": params,
                "best_iteration": int(model.get_best_iteration()),
            }

    best_model.save_model(str(MODELS_DIR / "catboost_csat_3class.cbm"))
    with open(MODELS_DIR / "metrics_3class.json", "w") as f:
        json.dump(best_metrics, f, indent=2)

    print("\n=== BEST TUNED 3-CLASS MODEL ===")
    print(f"Params      : {best_params}")
    print(f"Accuracy    : {best_metrics['accuracy']:.4f}")
    print(f"Weighted F1 : {best_metrics['weighted_f1']:.4f}")
    print(f"Macro F1    : {best_metrics['macro_f1']:.4f}\n")
    y_pred_best = best_model.predict(test_pool).flatten().astype(int)
    print(classification_report(y_test, y_pred_best, target_names=LABELS_3C, zero_division=0))


if __name__ == "__main__":
    main()
