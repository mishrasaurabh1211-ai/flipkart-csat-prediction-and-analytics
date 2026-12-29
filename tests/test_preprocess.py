import pandas as pd
from src.preprocess import clean_dataframe


def test_clean_dataframe_basic():
    sample = pd.DataFrame({
        "Unique id": ["u1", "u2"],
        "Order_id": ["o1", None],
        "Customer Remarks": ["Very bad and rude service!", None],
        "order_date_time": ["01/08/2023 10:00", None],
        "Issue_reported at": ["01/08/2023 10:00", "05/08/2023 14:00"],  # Tue, Sat
        "issue_responded": ["01/08/2023 09:50", "05/08/2023 14:30"],    # negative -> 0, 30 mins
        "Survey_response_Date": ["01-Aug-23", "05-Aug-23"],
        "connected_handling_time": [None, None],
        "Agent_name": ["A", "B"],
        "Customer_City": ["Kolkata", "Delhi"],
        "channel_name": ["Inbound", "Outcall"],
        "category": ["Returns", "Order Related"],
        "Sub-category": ["Reverse Pickup Enquiry", "Order status enquiry"],
        "Product_category": [None, "Electronics"],
        "Agent Shift": ["Morning", "Evening"],
        "Tenure Bucket": [">90", "On Job Training"],
        "Manager": ["M1", "M2"],
        "Supervisor": ["S1", "S2"],
        "Item_price": [999.0, 1500.0],
        "CSAT Score": [1, 5],
    })

    cleaned = clean_dataframe(sample)

    # Negative response time clipped to 0, valid duration preserved
    assert cleaned["response_time_mins"].tolist() == [0.0, 30.0]

    # Weekend flag (Tue=0, Sat=1)
    assert cleaned["is_weekend"].tolist() == [0, 1]

    # Missingness & text length signals
    assert cleaned["has_remarks"].tolist() == [1, 0]
    assert cleaned["remarks_len"].tolist() == [len("Very bad and rude service!"), 0]
    assert cleaned["has_order_id"].tolist() == [1, 0]
    assert cleaned["remarks_sentiment"].iloc[0] < 0
    assert cleaned["remarks_sentiment"].iloc[1] == 0.0

    # Categorical imputation
    assert cleaned["Product_category"].tolist() == ["Unknown", "Electronics"]

    # Ultra-sparse / raw columns dropped
    for col in ["Unique id", "Order_id", "Customer Remarks", "connected_handling_time", "Agent_name"]:
        assert col not in cleaned.columns
