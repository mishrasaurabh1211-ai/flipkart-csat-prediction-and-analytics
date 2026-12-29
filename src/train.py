from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/cleaned_csat.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "CSAT Score"
RANDOM_STATE = 42

CAT_COLS = [
    "channel_name",
    "category",
    "Sub-category",
    "Product_category",
    "Agent Shift",
    "Tenure Bucket",
    "Manager",
    "Supervisor",
]

NUM_COLS = [
    "response_time_mins",
    "Item_price",
    "is_weekend",
    "has_remarks",
    "remarks_len",
    "remarks_sentiment",
    "has_order_id",
]


def main():
    df = pd.read_csv(DATA_PATH)

    X = df[NUM_COLS + CAT_COLS].copy()
    y = df[TARGET_COL].astype(int)

    # Ensure categoricals are strings (CatBoost requirement)
    for col in CAT_COLS:
        X[col] = X[col].fillna("Unknown").astype(str)

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Train-only median imputation & 99th-percentile capping on continuous numerics
    caps_and_medians = {}
    for col in ["response_time_mins", "Item_price"]:
        median_val = float(X_train[col].median())
        p99_val = float(X_train[col].quantile(0.99))
        caps_and_medians[col] = {"median": median_val, "p99": p99_val}

        X_train[col] = X_train[col].fillna(median_val).clip(upper=p99_val)
        X_test[col] = X_test[col].fillna(median_val).clip(upper=p99_val)

    # Build CatBoost Pools with native categorical handling
    train_pool = Pool(X_train, y_train, cat_features=CAT_COLS)
    test_pool = Pool(X_test, y_test, cat_features=CAT_COLS)

    # Multi-class CatBoost with balanced class weights (replaces SMOTE + OHE)
    model = CatBoostClassifier(
        iterations=1200,
        learning_rate=0.06,
        depth=6,
        loss_function="MultiClass",
        eval_metric="TotalF1:average=Weighted",
        auto_class_weights="SqrtBalanced",
        random_seed=RANDOM_STATE,
        early_stopping_rounds=100,
        verbose=200,
    )

    model.fit(train_pool, eval_set=test_pool, use_best_model=True)

    # Save model & preprocessing metadata
    model.save_model(str(MODELS_DIR / "catboost_csat.cbm"))
    joblib.dump(
        {
            "num_cols": NUM_COLS,
            "cat_cols": CAT_COLS,
            "caps_and_medians": caps_and_medians,
            "classes": [int(c) for c in model.classes_],
            "random_state": RANDOM_STATE,
        },
        MODELS_DIR / "meta.joblib",
    )

    # Save test split for evaluate.py so metrics are strictly on untouched test data
    X_test.to_csv(MODELS_DIR / "X_test.csv", index=False)
    y_test.to_csv(MODELS_DIR / "y_test.csv", index=False)

    print(f"\nModel saved to       : {MODELS_DIR / 'catboost_csat.cbm'}")
    print(f"Metadata saved to    : {MODELS_DIR / 'meta.joblib'}")
    print(f"Train rows / Test rows: {len(X_train):,} / {len(X_test):,}")


if __name__ == "__main__":
    main()
