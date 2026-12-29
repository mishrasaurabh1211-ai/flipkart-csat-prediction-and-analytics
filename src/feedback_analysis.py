import os
import re
from collections import Counter
import pandas as pd
from src.preprocess import get_sentiment_score

ISSUE_KEYWORDS = {
    "Product Quality": [
        "damage", "damaged", "broken", "defect", "defective", "bad quality",
        "poor quality", "fake", "wrong item", "wrong product", "not working",
        "used product", "missing item", "missing part", "expired"
    ],
    "Delivery": [
        "late", "delay", "delayed", "slow delivery", "not delivered", "delivery boy",
        "courier", "ship", "shipping", "pickup", "reverse pickup", "reschedule",
        "cancelled", "cancel", "tracking", "out for delivery"
    ],
    "Pricing & Refund": [
        "refund", "price", "cost", "expensive", "overcharged", "payment",
        "money", "charged", "deducted", "billing", "cashback", "voucher",
        "discount", "return amount", "coin"
    ],
    "Customer Support": [
        "rude", "agent", "executive", "support", "service", "no response",
        "call", "disconnect", "worst service", "bad service", "unhelpful",
        "behavior", "behaviour", "escalat", "resolved", "unresolved", "wait"
    ],
}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "have", "from", "not", "but",
    "you", "your", "was", "are", "been", "were", "will", "would", "can", "could",
    "very", "too", "all", "had", "has", "got", "get", "my", "me", "i", "is", "it",
    "to", "of", "in", "on", "a", "an", "as", "at", "be", "by", "or", "so", "if",
    "they", "them", "their", "there", "please", "sir", "madam", "flipkart", "shopzilla", "shopzilla", "order",
    "product", "delivery", "service", "good", "nice", "great", "best", "thanks", "thank"
}


def tag_sentiment_label(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def extract_issues(text: str) -> list[str]:
    if not text or not str(text).strip():
        return []
    t = str(text).lower()
    matched = []
    for category, keywords in ISSUE_KEYWORDS.items():
        if any(kw in t for kw in keywords):
            matched.append(category)
    return matched if matched else ["General / Other"]


def analyze_remarks_df(df: pd.DataFrame, remark_col: str = "Customer Remarks") -> pd.DataFrame:
    out = df.copy()
    remarks = out[remark_col].fillna("").astype(str)
    out["sentiment_score"] = remarks.apply(get_sentiment_score)
    out["sentiment_label"] = out["sentiment_score"].apply(tag_sentiment_label)
    out["issues"] = remarks.apply(lambda x: ", ".join(extract_issues(x)) if x.strip() else "No Remarks")
    return out


def top_complaint_words(texts: pd.Series, top_n: int = 15) -> pd.DataFrame:
    counter = Counter()
    for t in texts.fillna("").astype(str):
        words = re.findall(r"[a-zA-Z]{3,}", t.lower())
        counter.update(w for w in words if w not in STOPWORDS)
    items = counter.most_common(top_n)
    return pd.DataFrame(items, columns=["Term", "Frequency"])


def get_priority_level(p_low: float, sentiment_score: float) -> str:
    if p_low >= 0.55 or (p_low >= 0.40 and sentiment_score <= -0.35):
        return "Critical"
    if p_low >= 0.35 or sentiment_score <= -0.50:
        return "High"
    if p_low >= 0.20 or sentiment_score < -0.05:
        return "Medium"
    return "Low"


def optional_gemini_summary(negative_samples: list[str]) -> str | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not negative_samples:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = (
            "Summarize the top 3-5 recurring customer complaints from these Flipkart "
            "support remarks and give 2 concise action items for the support team:\n\n"
            + "\n".join(f"- {s[:200]}" for s in negative_samples[:30])
        )
        response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return response.text
    except Exception as exc:
        return f"Gemini summary skipped: {exc}"
