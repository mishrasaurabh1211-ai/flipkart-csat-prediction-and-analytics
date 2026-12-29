# Flipkart Customer Service Satisfaction (CSAT) Prediction

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://flipkart-customer-service-satisfaction-prediction-hrk6kaiqvw6c.streamlit.app/)

**Live Demo:** [https://flipkart-customer-service-satisfaction-prediction-hrk6kaiqvw6c.streamlit.app/](https://flipkart-customer-service-satisfaction-prediction-hrk6kaiqvw6c.streamlit.app/)

## Project Overview
An end-to-end machine learning and customer support analytics project predicting **Flipkart Customer Satisfaction (CSAT)** from **85,907** historical support interactions (**20 columns**). The project started as an exploratory **Google Colab** benchmarking pipeline (5-class classification, SMOTE balancing, and a 5-model comparison) and evolved into a modular, production-ready **Python + CatBoost + VADER Sentiment** application deployed live on **Streamlit Community Cloud**.

## Objectives
- Audit and analyze **85,907** Flipkart customer support interaction records (**20 columns**)
- Identify key operational drivers influencing CSAT scores (`1–5`)
- Benchmark multiple classification models in Colab while handling severe class imbalance (`CSAT 5 = 69.4%`)
- Upgrade to a tuned **3-Class Classifier** (`Low (1–2)`, `Neutral (3)`, `High (4–5)`) using native CatBoost `cat_features`, `SqrtBalanced` class weights, and **VADER** sentiment analysis
- Deploy an interactive **Streamlit** dashboard for real-time individual ticket scoring, bulk CSV inference, AI-powered feedback analysis, early-warning escalation alerts, and SQLite category analytics

## Dataset
- **Source:** Flipkart Customer Support dataset (`Customer_support_data.csv` — **85,907 rows × 20 columns**)
- **Target Variable:** `CSAT Score` (`1` to `5`, heavily imbalanced toward score `5`; reframed in production to 3 tiers: **Low `1–2`**, **Neutral `3`**, **High `4–5`**)
- **Key Features Used:**
  - Engineered response time (`response_time_mins`, clipped at `>= 0`)
  - Temporal flag (`is_weekend`; noisy `reported_dayofweek` and `reported_hour` dropped)
  - Behavioral & missingness signals (`has_remarks`, `remarks_len`, `has_order_id`)
  - **NLP Sentiment (`remarks_sentiment`)** via **VADER** (`vaderSentiment`) compound score (`-1.0` to `+1.0`)
  - Operational metadata (`channel_name`, `category`, `Sub-category`, `Agent Shift`, `Tenure Bucket`, `Manager`, `Supervisor`)
  - Order details (`Item_price`, `Product_category` with missing values imputed as `'Unknown'`)

## Technologies Used
- **Language & Environment:** Python, Google Colab, Visual Studio Code
- **Data Processing & SQL:** Pandas, NumPy, SQLite (`sqlite3`)
- **NLP & AI:** VADER (`vaderSentiment`), Keyword Issue Tagging, Optional Gemini API (`google-genai`)
- **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn
- **Machine Learning & Balancing:** CatBoost (native `cat_features` + `SqrtBalanced`), Scikit-learn (`ColumnTransformer`, `RandomizedSearchCV`), imbalanced-learn (`SMOTE`), XGBoost, LightGBM
- **Testing & Deployment:** Pytest, Git/GitHub, Streamlit Community Cloud

## Project Workflow

### Part 1: Exploratory Research & Benchmarking (Google Colab `.ipynb`)
1. **Data Loading & Structural Auditing** — Verified shapes, dtypes, missingness (missing values bar plot), and class imbalance.
2. **Exploratory Data Analysis (EDA)** — Univariate/bivariate analysis, a **6×6 pair plot** (`n = 1,500`), and a **17×17 high-dimensional Pearson correlogram**.
3. **Data Wrangling & Feature Engineering** — Datetime parsing, `response_time_mins` calculation, missingness/text-length extraction, `is_weekend` flag, and dropping ultra-sparse/ID/noisy columns (`connected_handling_time`, `reported_dayofweek`, `reported_hour`, etc.).
4. **Leakage-Free Preprocessing & Balancing** — Train/test split (`66,223` train / `16,556` test, **14 features**), train-only median imputation and 99th-percentile capping, `ColumnTransformer` encoding/scaling, and **SMOTE** applied strictly to the training set.
5. **Model Benchmarking (5 Models)** — Evaluated Logistic Regression, Random Forest, LightGBM, XGBoost, and CatBoost on Accuracy, Weighted Precision/Recall/F1, and Macro F1.
6. **Hyperparameter Tuning & Interpretation** — Tuned **CatBoost** with `RandomizedSearchCV`, analyzed the class-level report, and extracted the **Top 15 CSAT drivers** with business recommendations.

### Part 2: Production Pipeline & Live Web App (Local + Streamlit Cloud)
1. **Modular Source Code (`src/`)** — Separated preprocessing (`preprocess.py`), training (`train_3class.py`), hyperparameter tuning (`tune_3class.py`), and NLP/AI feedback analysis (`feedback_analysis.py`).
2. **3-Class Reframing + VADER Sentiment** — Added VADER compound sentiment scores, switched to native CatBoost `cat_features` with `SqrtBalanced` weighting, and tuned `depth=6`, `learning_rate=0.05`, and `l2_leaf_reg=5.0`.
3. **Interactive Dashboard (`app.py`)** — Built with two clean top-level sections and sidebar **Threshold Tuning** sliders (`Neutral (3) min probability` and `Critical Alert min P(Low)`):
   - **Individual Checking:** Single-ticket 3-class prediction, live VADER sentiment scoring, automatic issue-theme detection, priority alert banner (`Critical`, `High`, `Medium`, `Low`), and class probability progress bars.
   - **Bulk CSV Upload** *(single upload powers all four analytics views)*:
     - **Predictions:** KPI summary cards, color-coded discrete 3-class Plotly bar chart, preview table, and downloadable `csat_3class_predictions.csv`.
     - **Feedback Analysis:** Positive/Neutral/Negative breakdown, issue theme extraction (*Customer Support*, *Pricing & Refund*, *Delivery*, *Product Quality*), top negative complaint keywords, and optional **Gemini API** executive summary.
     - **Early-Warning System:** Flags high-risk tickets by combining `P(Low)` with remark sentiment, with priority filters and a downloadable urgent escalation queue.
     - **Category Analytics (SQL):** In-memory **SQLite** aggregation queries across `Product_category`, `category`, `channel_name`, and `Sub-category` to highlight highest dissatisfaction rates and complaint volumes.

## Model Results

### 1. Google Colab 5-Model Benchmark (OHE + SMOTE, 5-Class)
| Rank | Model | Accuracy | Weighted F1 | Macro F1 | Train Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **CatBoost (Phase 5 Tuned)** | 0.6823 | **0.6190** | 0.2522 | — |
| 1 (default) | **CatBoost (Phase 4 Default)** | 0.6863 | 0.6188 | 0.2514 | 622.16 |
| 2 | **XGBoost** | 0.6766 | 0.6164 | 0.2522 | 53.18 |
| 3 | **LightGBM** | **0.6868** | 0.6153 | 0.2451 | **24.27** |
| 4 | **Random Forest** | 0.5782 | 0.5899 | **0.2803** | 54.98 |
| 5 | **Logistic Regression** | 0.3272 | 0.3975 | 0.2178 | 56.14 |

- **Class-Level Highlights (Colab Tuned 5-Class CatBoost):** Strongly predicts **CSAT 5** (`0.8130` F1, `0.9163` recall) and flags **CSAT 1** detractors (`0.3712` F1, `0.4240` precision); middle classes (**CSAT 2–4**) remain challenging (`0.0137`–`0.0455` F1) due to severe class imbalance.

### 2. Production Model Progression (Native CatBoost, Untouched Test Set: `n = 17,182`)
| Iteration | Formulation | Accuracy | Weighted F1 | Macro F1 | QWK | CSAT 1 PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`Balanced`) | 5-Class (`Sqrt` off) | 0.3764 | 0.4390 | 0.2472 | 0.2514 | 0.3639 |
| Improved (`SqrtBalanced`) | 5-Class | 0.6943 | 0.6208 | 0.2453 | 0.3147 | 0.3944 |
| + VADER Sentiment | 5-Class | 0.7086 | 0.6357 | 0.2598 | 0.3847 | 0.4950 |
| **3-Class Baseline (`depth=6, lr=0.06`)** | **3-Class + VADER** | 0.8356 | 0.8168 | **0.4616** | — | — |
| **3-Class Tuned (`depth=6, lr=0.05, l2=5.0`)** *(Deployed)* | **3-Class + VADER** | **0.8365** | **0.8174** | 0.4610 | — | — |

- **Class-Level Highlights (Deployed Tuned 3-Class Model):**
  - **High (4–5):** `0.91` F1 (`0.88` precision, `0.94` recall)
  - **Low (1–2):** `0.48` F1 (`0.53` precision, `0.43` recall)
  - **Neutral (3):** Rare class (`3.0%` support, `511 / 17,182`); surfaced dynamically via the sidebar probability threshold slider without retraining.

## Key Drivers & Insights
1. **`response_time_mins` (`11.78`)** — #1 controllable driver; CSAT 1 waits a median of `21 mins` vs. `5 mins` for CSAT 5.
2. **`Sub-category_Reverse Pickup Enquiry` (`4.48`) & Returns (`category_Returns`: `2.33`, `Sub-category_Return request`: `2.16`)** — Major issue-driven pain points.
3. **`Agent Shift_Morning` (`3.63`) & `Agent Shift_Evening` (`2.38`)** — Morning shift trails peers in average CSAT (`4.19`).
4. **`channel_name_Inbound` (`3.54`) & `Tenure Bucket_>90` (`3.12`)** — Inbound volume and agent experience strongly shape outcomes.
5. **`remarks_len` (`2.64`) & `has_remarks` (`2.38`)** — Detailed customer remarks act as an early warning signal for dissatisfaction.
6. **Category Hotspots (SQL Analytics)** — Highest dissatisfaction rates in **GiftCard (`42.31%`)**, **Furniture (`30.36%`)**, and **Mobile (`30.15%`)**; highest low-CSAT complaint volume in **Electronics (`937`)**.
7. **Feedback Themes (VADER + NLP)** — **Customer Support** is the most frequently cited specific complaint theme ahead of **Pricing & Refund**, **Delivery**, and **Product Quality**.

## Project Structure
```text
├── app.py                        # Streamlit web dashboard
├── requirements.txt              # Deployment dependencies
├── data/
│   └── sample_bulk_tickets.csv   # 200-row sample CSV for testing bulk upload
├── models/
│   ├── catboost_csat_3class.cbm  # Deployed tuned 3-class CatBoost model
│   ├── meta.joblib               # Feature lists, caps, and medians
│   └── metrics_3class.json       # Untouched test-set evaluation metrics
├── src/
│   ├── preprocess.py             # Inference-safe cleaning & VADER sentiment
│   ├── train_3class.py           # 3-class CatBoost training pipeline
│   ├── tune_3class.py            # Hyperparameter tuning script
│   └── feedback_analysis.py      # Issue tagging, keywords & optional Gemini summary
└── tests/
    └── test_preprocess.py        # Pytest unit tests


## Author
**Saurabh Mishra**  
M.Sc. Data Science – St. Xavier’s College, Kolkata  
[GitHub](https://github.com/mishrasaurabh1211-ai) | [LinkedIn](https://www.linkedin.com/in/saurabh-mishra-99081737a)
