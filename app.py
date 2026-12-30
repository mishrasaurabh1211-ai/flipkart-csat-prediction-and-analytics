import json
import sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from catboost import CatBoostClassifier, Pool
from src.preprocess import clean_dataframe, get_sentiment_score
from src.feedback_analysis import (
    analyze_remarks_df,
    extract_issues,
    optional_gemini_summary,
    tag_sentiment_label,
    top_complaint_words,
)

st.set_page_config(
    page_title="Flipkart CSAT & Support Analytics",
    page_icon="📦",
    layout="wide",
)

MODELS_DIR = Path("models")
CLEAN_DATA_PATH = Path("data/cleaned_csat.csv")
LABELS_3C = ["Low (1-2)", "Neutral (3)", "High (4-5)"]


def apply_neutral_threshold(probas: np.ndarray, neutral_thresh: float) -> np.ndarray:
    preds = np.argmax(probas, axis=1)
    mask = (probas[:, 1] >= neutral_thresh) & (preds != 0)
    preds[mask] = 1
    return preds


def tuned_priority(p_low: float, sentiment_score: float, crit_thresh: float) -> str:
    if p_low >= crit_thresh or (p_low >= max(0.25, crit_thresh - 0.15) and sentiment_score <= -0.35):
        return "Critical"
    if p_low >= max(0.20, crit_thresh - 0.20) or sentiment_score <= -0.50:
        return "High"
    if p_low >= 0.20 or sentiment_score < -0.05:
        return "Medium"
    return "Low"


@st.cache_resource
def load_artifacts():
    meta = joblib.load(MODELS_DIR / "meta.joblib")
    model = CatBoostClassifier()
    model.load_model(str(MODELS_DIR / "catboost_csat_3class.cbm"))
    with open(MODELS_DIR / "metrics_3class.json") as f:
        metrics = json.load(f)
    return model, meta, metrics


@st.cache_data
def load_dropdown_options(cat_cols):
    if CLEAN_DATA_PATH.exists():
        df_ref = pd.read_csv(CLEAN_DATA_PATH, usecols=cat_cols)
        return {
            col: sorted(df_ref[col].fillna("Unknown").astype(str).unique().tolist())
            for col in cat_cols
        }
    return {col: ["Unknown"] for col in cat_cols}


model, meta, metrics = load_artifacts()
cat_cols = meta["cat_cols"]
num_cols = meta["num_cols"]
feature_cols = num_cols + cat_cols
caps = meta["caps_and_medians"]
options = meta.get("cat_options") or load_dropdown_options(cat_cols)

# === SIDEBAR ===
with st.sidebar:
    st.header("📊 3-Class Model Performance")
    st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    st.metric("Weighted F1", f"{metrics['weighted_f1']:.3f}")
    st.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    st.caption("Classes: Low (1–2) | Neutral (3) | High (4–5)")
    st.caption("Model: CatBoost + VADER Sentiment (SqrtBalanced)")
    st.divider()
    st.subheader("🎛️ Threshold Tuning")
    neutral_thresh = st.slider("Neutral (3) min probability", 0.05, 0.50, 0.20, 0.01)
    crit_thresh = st.slider("Critical Alert min P(Low)", 0.30, 0.80, 0.55, 0.01)

# === MAIN UI ===
st.title("📦 Flipkart CSAT & Support Analytics")
st.write("3-Class CSAT Prediction, AI Feedback Analysis, Early-Warning Alerts & Category Analytics.")

tab_single, tab_bulk = st.tabs([
    "✍️ Individual Checking",
    "📂 Bulk CSV Upload",
])

# ------------------------------------------------------------------
# TAB 1: INDIVIDUAL CHECKING
# ------------------------------------------------------------------
with tab_single:
    c1, c2, c3 = st.columns(3)
    with c1:
        response_time = st.number_input("Response Time (mins)", min_value=0.0, value=10.0, step=1.0)
        item_price = st.number_input("Item Price (₹)", min_value=0.0, value=float(caps["Item_price"]["median"]), step=50.0)
        is_weekend = st.selectbox("Reported on Weekend?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        has_order_id = st.selectbox("Has Order ID?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

    with c2:
        channel_name = st.selectbox("Channel", options["channel_name"])
        category = st.selectbox("Category", options["category"])
        sub_category = st.selectbox("Sub-category", options["Sub-category"])
        product_category = st.selectbox("Product Category", options["Product_category"])

    with c3:
        agent_shift = st.selectbox("Agent Shift", options["Agent Shift"])
        tenure_bucket = st.selectbox("Tenure Bucket", options["Tenure Bucket"])
        manager = st.selectbox("Manager", options["Manager"])
        supervisor = st.selectbox("Supervisor", options["Supervisor"])

    remarks = st.text_area("Customer Remarks (optional)", placeholder="Leave blank if no remarks")

    if st.button("Predict CSAT Tier", type="primary"):
        sentiment_score = get_sentiment_score(remarks)
        sentiment_label = tag_sentiment_label(sentiment_score)
        issues = extract_issues(remarks)

        row = pd.DataFrame([{
            "response_time_mins": float(np.clip(response_time, 0, caps["response_time_mins"]["p99"])),
            "Item_price": float(np.clip(item_price, 0, caps["Item_price"]["p99"])),
            "is_weekend": int(is_weekend),
            "has_remarks": int(len(remarks.strip()) > 0),
            "remarks_len": len(remarks),
            "remarks_sentiment": float(sentiment_score),
            "has_order_id": int(has_order_id),
            "channel_name": str(channel_name),
            "category": str(category),
            "Sub-category": str(sub_category),
            "Product_category": str(product_category),
            "Agent Shift": str(agent_shift),
            "Tenure Bucket": str(tenure_bucket),
            "Manager": str(manager),
            "Supervisor": str(supervisor),
        }])[feature_cols]

        pool = Pool(row, cat_features=cat_cols)
        proba = model.predict_proba(pool)[0]
        pred_idx = int(apply_neutral_threshold(np.array([proba]), neutral_thresh)[0])
        p_low = float(proba[0])
        priority = tuned_priority(p_low, sentiment_score, crit_thresh)

        if priority == "Critical":
            st.error(f"🚨 **CRITICAL ALERT** — Predicted: **{LABELS_3C[pred_idx]}** | P(Low) = {p_low:.1%} — Escalate immediately!")
        elif priority == "High":
            st.warning(f"⚠️ **HIGH PRIORITY** — Predicted: **{LABELS_3C[pred_idx]}** | P(Low) = {p_low:.1%}")
        elif pred_idx == 1:
            st.info(f"Predicted Tier: **{LABELS_3C[pred_idx]}** | Priority: **{priority}**")
        else:
            st.success(f"Predicted Tier: **{LABELS_3C[pred_idx]}** | Priority: **{priority}**")

        if remarks.strip():
            st.caption(
                f"VADER Sentiment: **{sentiment_label}** ({sentiment_score:+.3f}) | "
                f"Detected Issue(s): **{', '.join(issues)}**"
            )

        st.subheader("Class Probabilities")
        for lbl, score in zip(LABELS_3C, proba):
            st.progress(float(score), text=f"{lbl}: {score:.1%}")

# ------------------------------------------------------------------
# TAB 2: BULK CSV UPLOAD (SINGLE UPLOADER + 3 SUB-TABS)
# ------------------------------------------------------------------
with tab_bulk:
    uploaded = st.file_uploader("Upload Flipkart support CSV (used across all bulk analytics below)", type="csv", key="shared_bulk_csv")

    if uploaded is None:
        st.info("Upload a CSV file above to unlock Bulk Predictions, Feedback Analysis, Early-Warning System, and Category Analytics.")
    else:
        try:
            raw_df = pd.read_csv(uploaded)
            cleaned_df = clean_dataframe(raw_df) if "Issue_reported at" in raw_df.columns else raw_df.copy()
        except Exception as err:
            st.error(f"Could not process CSV: {err}")
            st.stop()

        missing = [c for c in feature_cols if c not in cleaned_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
            st.stop()

        # Run model inference once for all sub-tabs
        X_batch = cleaned_df[feature_cols].copy()
        for col in ["response_time_mins", "Item_price"]:
            X_batch[col] = X_batch[col].fillna(caps[col]["median"]).clip(upper=caps[col]["p99"])
        for col in cat_cols:
            X_batch[col] = X_batch[col].fillna("Unknown").astype(str)

        pool = Pool(X_batch, cat_features=cat_cols)
        probas = model.predict_proba(pool)
        preds = apply_neutral_threshold(probas, neutral_thresh)

        scored_df = cleaned_df.copy()
        scored_df["predicted_tier"] = [LABELS_3C[i] for i in preds]
        scored_df["p_low"] = np.round(probas[:, 0], 4)
        scored_df["p_neutral"] = np.round(probas[:, 1], 4)
        scored_df["p_high"] = np.round(probas[:, 2], 4)
        scored_df["priority"] = [
            tuned_priority(float(p), float(s), crit_thresh)
            for p, s in zip(scored_df["p_low"], scored_df["remarks_sentiment"])
        ]

        # Top KPI Summary for the uploaded CSV
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Tickets", f"{len(scored_df):,}")
        k2.metric("High (4–5)", f"{(preds == 2).sum():,}")
        k3.metric("Neutral (3)", f"{(preds == 1).sum():,}")
        k4.metric("Low (1–2)", f"{(preds == 0).sum():,}")

        sub_pred, sub_fb, sub_ew, sub_sql = st.tabs([
            "📈 Predictions",
            "💬 Feedback Analysis",
            "🚨 Early-Warning System",
            "📊 Category Analytics (SQL)",
        ])

        # --- Sub-tab A: Predictions ---
        with sub_pred:
            counts = scored_df["predicted_tier"].value_counts().reindex(LABELS_3C, fill_value=0).reset_index()
            counts.columns = ["Tier", "count"]
            fig = px.bar(
                counts,
                x="Tier",
                y="count",
                text="count",
                color="Tier",
                color_discrete_map={
                    "Low (1-2)": "#e74c3c",
                    "Neutral (3)": "#f39c12",
                    "High (4-5)": "#2ecc71",
                },
                title="Predicted 3-Class CSAT Distribution",
            )
            fig.update_xaxes(categoryorder="array", categoryarray=LABELS_3C)
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(scored_df.head(100), use_container_width=True)
            st.download_button(
                "Download 3-Class Predictions CSV",
                scored_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="csat_3class_predictions.csv",
                mime="text/csv",
            )

        # --- Sub-tab B: Feedback Analysis ---
        with sub_fb:
            if "Customer Remarks" not in raw_df.columns:
                st.warning("The uploaded CSV does not contain a Customer Remarks column.")
            else:
                fb_raw = raw_df[raw_df["Customer Remarks"].notna() & (raw_df["Customer Remarks"].astype(str).str.strip() != "")]
                if fb_raw.empty:
                    st.info("No non-empty customer remarks found in the uploaded CSV.")
                else:
                    fb_df = analyze_remarks_df(fb_raw)
                    fk1, fk2, fk3, fk4 = st.columns(4)
                    fk1.metric("Remarks Analysed", f"{len(fb_df):,}")
                    fk2.metric("Positive", f"{(fb_df['sentiment_label'] == 'Positive').sum():,}")
                    fk3.metric("Neutral", f"{(fb_df['sentiment_label'] == 'Neutral').sum():,}")
                    fk4.metric("Negative", f"{(fb_df['sentiment_label'] == 'Negative').sum():,}")

                    c_left, c_right = st.columns(2)
                    with c_left:
                        sent_counts = fb_df["sentiment_label"].value_counts().reset_index()
                        sent_counts.columns = ["Sentiment", "Count"]
                        fig_s = px.pie(
                            sent_counts,
                            names="Sentiment",
                            values="Count",
                            color="Sentiment",
                            color_discrete_map={"Positive": "#2ecc71", "Neutral": "#f39c12", "Negative": "#e74c3c"},
                            title="Sentiment Breakdown of Customer Remarks",
                        )
                        st.plotly_chart(fig_s, use_container_width=True)

                    with c_right:
                        issue_series = fb_df["issues"].str.split(", ").explode()
                        issue_counts = issue_series.value_counts().reset_index()
                        issue_counts.columns = ["Issue Theme", "Count"]
                        fig_i = px.bar(
                            issue_counts,
                            x="Count",
                            y="Issue Theme",
                            orientation="h",
                            text="Count",
                            title="Frequently Mentioned Issue Themes",
                        )
                        fig_i.update_layout(yaxis={"categoryorder": "total ascending"})
                        st.plotly_chart(fig_i, use_container_width=True)

                    neg_df = fb_df[fb_df["sentiment_label"] == "Negative"]
                    st.subheader("Top Terms in Negative Remarks")
                    terms_df = top_complaint_words(neg_df["Customer Remarks"], top_n=15)
                    if not terms_df.empty:
                        fig_t = px.bar(terms_df, x="Term", y="Frequency", text="Frequency", title="Most Frequent Complaint Keywords")
                        st.plotly_chart(fig_t, use_container_width=True)

                    if st.button("Generate Gemini Executive Summary (Optional)"):
                        summary = optional_gemini_summary(neg_df["Customer Remarks"].dropna().tolist())
                        if summary:
                            st.info(summary)
                        else:
                            st.warning("Set GEMINI_API_KEY in PowerShell to enable live Gemini summaries.")

        # --- Sub-tab C: Early-Warning System ---
        with sub_ew:
            c_crit = (scored_df["priority"] == "Critical").sum()
            c_high = (scored_df["priority"] == "High").sum()
            c_med = (scored_df["priority"] == "Medium").sum()
            c_low = (scored_df["priority"] == "Low").sum()

            e1, e2, e3, e4 = st.columns(4)
            e1.metric("🚨 Critical", int(c_crit))
            e2.metric("⚠️ High", int(c_high))
            e3.metric("🟡 Medium", int(c_med))
            e4.metric("✅ Low", int(c_low))

            if c_crit > 0:
                st.error(f"**Immediate Attention Required:** {c_crit} critical ticket(s) detected with high dissatisfaction risk.")

            selected_priorities = st.multiselect(
                "Filter Escalation Queue by Priority",
                ["Critical", "High", "Medium", "Low"],
                default=["Critical", "High"],
            )
            queue = scored_df[scored_df["priority"].isin(selected_priorities)].sort_values("p_low", ascending=False)
            st.dataframe(queue, use_container_width=True)
            st.download_button(
                "Download Urgent Escalation Queue CSV",
                queue.to_csv(index=False).encode("utf-8-sig"),
                file_name="early_warning_queue.csv",
                mime="text/csv",
            )

        # --- Sub-tab D: Category Analytics (SQL) ---
        with sub_sql:
            conn = sqlite3.connect(":memory:")
            scored_df.to_sql("tickets", conn, index=False, if_exists="replace")

            group_col = st.selectbox(
                "Analyze complaints & satisfaction by:",
                ["Product_category", "category", "channel_name", "Sub-category"],
            )

            has_actual_csat = "CSAT Score" in scored_df.columns
            if has_actual_csat:
                query = f"""
                    SELECT
                        "{group_col}" AS segment,
                        COUNT(*) AS total_tickets,
                        ROUND(AVG("CSAT Score"), 2) AS avg_csat,
                        SUM(CASE WHEN "CSAT Score" <= 2 THEN 1 ELSE 0 END) AS low_csat_tickets,
                        ROUND(100.0 * SUM(CASE WHEN "CSAT Score" <= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS low_csat_rate_pct,
                        ROUND(AVG(response_time_mins), 1) AS avg_response_mins
                    FROM tickets
                    GROUP BY "{group_col}"
                    ORDER BY low_csat_rate_pct DESC
                """
            else:
                st.caption("No CSAT Score column found — showing analytics based on **predicted** Low (1–2) tier.")
                query = f"""
                    SELECT
                        "{group_col}" AS segment,
                        COUNT(*) AS total_tickets,
                        ROUND(100.0 * AVG(p_low), 2) AS avg_p_low_pct,
                        SUM(CASE WHEN predicted_tier = 'Low (1-2)' THEN 1 ELSE 0 END) AS low_csat_tickets,
                        ROUND(100.0 * SUM(CASE WHEN predicted_tier = 'Low (1-2)' THEN 1 ELSE 0 END) / COUNT(*), 2) AS low_csat_rate_pct,
                        ROUND(AVG(response_time_mins), 1) AS avg_response_mins
                    FROM tickets
                    GROUP BY "{group_col}"
                    ORDER BY low_csat_rate_pct DESC
                """

            summary_sql = pd.read_sql_query(query, conn)
            conn.close()

            c_a, c_b = st.columns(2)
            with c_a:
                fig_rate = px.bar(
                    summary_sql.head(15),
                    x="low_csat_rate_pct",
                    y="segment",
                    orientation="h",
                    text="low_csat_rate_pct",
                    title=f"Highest Low-CSAT Rate (%) by {group_col}",
                    labels={"low_csat_rate_pct": "Low CSAT Rate (%)", "segment": group_col},
                )
                fig_rate.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_rate, use_container_width=True)

            with c_b:
                fig_vol = px.bar(
                    summary_sql.sort_values("low_csat_tickets", ascending=False).head(15),
                    x="low_csat_tickets",
                    y="segment",
                    orientation="h",
                    text="low_csat_tickets",
                    title=f"Most Low-CSAT Tickets (Count) by {group_col}",
                    labels={"low_csat_tickets": "Low CSAT Tickets", "segment": group_col},
                )
                fig_vol.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_vol, use_container_width=True)

            st.subheader("SQL Summary Table")
            st.dataframe(summary_sql, use_container_width=True)
