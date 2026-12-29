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

    # Stratified 80/20 split on the 3 classes
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    # Apply train-only median imputation & p99 capping
    for col in ["response_time_mins", "Item_price"]:
        X_train[col] = X_train[col].fillna(caps[col]["median"]).clip(upper=caps[col]["p99"])
        X_test[col] = X_test[col].fillna(caps[col]["median"]).clip(upper=caps[col]["p99"])

    train_pool = Pool(X_train, y_train, cat_features=cat_cols)
    test_pool = Pool(X_test, y_test, cat_features=cat_cols)

    model = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.06,
        depth=6,
        loss_function="MultiClass",
        eval_metric="TotalF1:average=Macro",
        auto_class_weights="SqrtBalanced",
        random_seed=random_state,
        early_stopping_rounds=100,
        verbose=200,
    )
    model.fit(train_pool, eval_set=test_pool, use_best_model=True)
    model.save_model(str(MODELS_DIR / "catboost_csat_3class.cbm"))

    y_pred = model.predict(test_pool).flatten().astype(int)
    acc = float(accuracy_score(y_test, y_pred))
    wf1 = float(f1_score(y_test, y_pred, average="weighted"))
    mf1 = float(f1_score(y_test, y_pred, average="macro"))
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    print("\n=== 3-CLASS EVALUATION ON UNTOUCHED TEST SET ===")
    print(f"Accuracy    : {acc:.4f}")
    print(f"Weighted F1 : {wf1:.4f}")
    print(f"Macro F1    : {mf1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=LABELS_3C, zero_division=0))
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(matrix)

    with open(MODELS_DIR / "metrics_3class.json", "w") as f:
        json.dump(
            {
                "labels": LABELS_3C,
                "accuracy": acc,
                "weighted_f1": wf1,
                "macro_f1": mf1,
                "confusion_matrix": matrix.tolist(),
            },
            f,
            indent=2,
        )

    print(f"\nSaved model to   : {MODELS_DIR / 'catboost_csat_3class.cbm'}")
    print(f"Saved metrics to : {MODELS_DIR / 'metrics_3class.json'}")


if __name__ == "__main__":
    main()
