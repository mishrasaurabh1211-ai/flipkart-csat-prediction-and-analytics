from pathlib import Path
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA_PATH = Path("data/Customer_support_data.csv")
OUTPUT_PATH = Path("data/cleaned_csat.csv")

_ANALYZER = SentimentIntensityAnalyzer()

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

DROP_COLS = [
    "Unique id",
    "Order_id",
    "Customer Remarks",
    "order_date_time",
    "Issue_reported at",
    "issue_responded",
    "Survey_response_Date",
    "connected_handling_time",
    "Agent_name",
    "Customer_City",
]


def get_sentiment_score(text) -> float:
    if pd.isna(text) or not str(text).strip():
        return 0.0
    return float(_ANALYZER.polarity_scores(str(text))["compound"])


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()

    # 1. Datetime parsing & response time
    reported = pd.to_datetime(df_clean["Issue_reported at"], format="%d/%m/%Y %H:%M", errors="coerce")
    responded = pd.to_datetime(df_clean["issue_responded"], format="%d/%m/%Y %H:%M", errors="coerce")
    df_clean["response_time_mins"] = ((responded - reported).dt.total_seconds() / 60.0).clip(lower=0)

    # 2. Temporal flag
    df_clean["is_weekend"] = reported.dt.day_of_week.isin([5, 6]).astype(int)

    # 3. Missingness, remark-length, and VADER sentiment signals
    df_clean["has_remarks"] = df_clean["Customer Remarks"].notna().astype(int)
    df_clean["remarks_len"] = df_clean["Customer Remarks"].fillna("").astype(str).str.len()
    df_clean["remarks_sentiment"] = df_clean["Customer Remarks"].apply(get_sentiment_score)
    df_clean["has_order_id"] = df_clean["Order_id"].notna().astype(int)

    # 4. Categorical imputation (for CatBoost native cat_features)
    for col in CAT_COLS:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna("Unknown").astype(str)

    # 5. Drop unused/ultra-sparse/ID/raw datetime columns
    df_clean = df_clean.drop(columns=[c for c in DROP_COLS if c in df_clean.columns])

    # 6. Ensure target is clean numeric (only when present, e.g. training)
    if "CSAT Score" in df_clean.columns:
        df_clean["CSAT Score"] = pd.to_numeric(df_clean["CSAT Score"], errors="coerce")
        df_clean = df_clean.dropna(subset=["CSAT Score"]).copy()
        df_clean["CSAT Score"] = df_clean["CSAT Score"].astype(int)

    return df_clean


if __name__ == "__main__":
    raw_df = pd.read_csv(DATA_PATH)
    cleaned_df = clean_dataframe(raw_df)
    cleaned_df = clean_dataframe(raw_df)
    cleaned_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Raw shape    : {raw_df.shape}")
    print(f"Cleaned shape: {cleaned_df.shape}")
    print(f"Saved to     : {OUTPUT_PATH}")
