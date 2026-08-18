# 🛡️ Customer Retention Intelligence

An end-to-end, production-grade **Customer Retention Analytics & Churn Prediction Platform** built for subscription businesses.

The platform transforms raw customer data into actionable retention strategies through exploratory data analysis, machine learning pipelines with class imbalance handling, authentic SHAP explainability, a 2x2 Value-vs-Risk customer segmentation framework, a rule-based retention recommendation engine, and an interactive modern Streamlit dashboard.

---

## 📌 Table of Contents
- [Executive Summary](#-executive-summary)
- [Business Problem & Strategic Impact](#-business-problem--strategic-impact)
- [System Architecture](#-system-architecture)
- [Dataset & Feature Taxonomy](#-dataset--feature-taxonomy)
- [Data Preprocessing & Feature Engineering](#-data-preprocessing--feature-engineering)
- [Machine Learning Modeling & Benchmarks](#-machine-learning-modeling--benchmarks)
- [SHAP Model Explainability](#-shap-model-explainability)
- [2x2 Customer Value vs. Risk Segmentation](#-2x2-customer-value-vs-risk-segmentation)
- [Retention Recommendation Engine](#-retention-recommendation-engine)
- [Interactive Streamlit Dashboard](#-interactive-streamlit-dashboard)
- [Project Directory Structure](#-project-directory-structure)
- [Tech Stack](#-tech-stack)
- [Quickstart: How to Run Locally](#-quickstart-how-to-run-locally)
- [Strategic Business Recommendations](#-strategic-business-recommendations)
- [Limitations & Future Roadmap](#-limitations--future-roadmap)

---

## 🚀 Executive Summary

Customer acquisition cost (CAC) in telecommunications and SaaS is **5x to 7x higher** than retention. In an industry with average monthly churn rates between 2% and 3%, proactive customer retention directly protects annual recurring revenue (ARR) and customer lifetime value (LTV).

**Customer Retention Intelligence** delivers a full-lifecycle retention solution:
1. **Predicts Individual Risk:** Evaluates customer profiles using calibrated ML models (Random Forest, XGBoost, Logistic Regression).
2. **Explains Key Drivers:** Quantifies exact positive and negative churn contributions via local and global SHAP attributions.
3. **Segments the Customer Base:** Categorizes accounts into a 2x2 Value vs. Churn Hazard matrix to allocate retention budgets effectively.
4. **Prescribes Actionable Playbooks:** Automatically triggers targeted retention offers (contract lock-ins, support bundles, pricing audits) with transparent business rationales.

---

## 🎯 Business Problem & Strategic Impact

Subscription-based telecom providers face continuous revenue erosion due to contract non-commitment, lack of technical support adoption, and unmonitored price sensitivity. 

### Core Objectives:
- **Minimize False Negatives:** Prioritize model Recall over raw accuracy to prevent missed churn events.
- **Explainable Decisions:** Equip customer success and support agents with transparent reasoning behind each customer's risk score.
- **Maximized ROI on Retention Spend:** Focus high-touch interventions exclusively on high-value accounts while utilizing automated campaigns for standard tiers.

---

## 🏗️ System Architecture

```
[Raw Customer Data (7,043 rows)]
                │
                ▼
   [Data Processing & Cleaning] ──────► [Feature Engineering]
   (TotalCharges & 0-tenure fix)        (Tenure Cohorts, Service Counts)
                │                                    │
                ▼                                    ▼
   [Scikit-Learn Preprocessor]          [2x2 Value-vs-Risk Segmentation]
   (StandardScaler + OneHotEncoder)     (HV/HR, HV/LR, LV/HR, LV/LR)
                │
                ▼
   [Model Training & Imbalance Handling]
   (Logistic Reg, Random Forest, XGBoost)
                │
                ├────────────────────────┬────────────────────────┐
                ▼                        ▼                        ▼
     [Model Metrics JSON]        [Test-Set SHAP]          [Trained Pickles]
     (ROC-AUC, Precision, PR)    (TreeExplainer Sample)   (Serialized Pipelines)
                │                        │                        │
                └────────────────────────┼────────────────────────┘
                                         ▼
                     [Customer Retention Platform]
                     ├─ 📊 Executive Overview
                     ├─ 🎯 Real-Time Risk Predictor
                     ├─ 👥 Customer Segmentation
                     ├─ 📈 Churn Analytics
                     └─ 🤖 Model Insights & Curves
```

---

## 📊 Dataset & Feature Taxonomy

The project analyzes the **Telco Customer Churn** dataset (7,043 subscriber records, 21 attributes):

- **Target Variable:** `Churn` (Yes = 1, No = 0) — **26.5% baseline churn rate** (imbalanced).
- **Numerical Features (3):**
  - `tenure`: Customer subscription length (0 to 72 months).
  - `MonthlyCharges`: Monthly bill amount ($18.25 to $118.75).
  - `TotalCharges`: Cumulative spend ($18.80 to $8,684.80; 11 zero-tenure entries imputed cleanly with $0.00).
- **Categorical Features (16):**
  - *Demographics:* `gender`, `SeniorCitizen`, `Partner`, `Dependents`.
  - *Phone Services:* `PhoneService`, `MultipleLines`.
  - *Internet & Security Services:* `InternetService` (Fiber optic, DSL, No), `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`.
  - *Contract & Billing:* `Contract` (Month-to-month, One year, Two year), `PaperlessBilling`, `PaymentMethod` (Electronic check, Mailed check, Bank transfer, Credit card).

---

## ⚙️ Data Preprocessing & Feature Engineering

1. **Pipeline Construction (`src/data_processing.py`):**
   - Built inside a Scikit-Learn `ColumnTransformer` to prevent data leakage during inference.
   - **Numerical Pipeline:** `SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()`.
   - **Categorical Pipeline:** `SimpleImputer(strategy='most_frequent')` $\rightarrow$ `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
2. **Derived Business Features (`src/feature_engineering.py`):**
   - `TenureGroup`: Binned customer lifecycle cohorts (`0-12 Months`, `13-24 Months`, `25-48 Months`, `49-72 Months`).
   - `MonthlyChargeBand`: Spending tiers (`Low <$35`, `Medium $35-$70`, `High $70-$95`, `Very High >$95`).
   - `ServiceCount`: Total count of active value-added services ($0 \dots 6$).
   - `HasSecurityOrSupport`: Indicator for critical churn-mitigating add-on services.
   - `IsAutoPay`: Indicator for automated payment methods.

---

## 🤖 Machine Learning Modeling & Benchmarks

To address the 26.5% class imbalance, all models incorporate weighting strategies:
- **Logistic Regression:** `class_weight='balanced'`, `max_iter=1000`.
- **Random Forest:** `n_estimators=200`, `max_depth=10`, `class_weight='balanced'`, `min_samples_split=5`.
- **XGBoost:** `n_estimators=200`, `learning_rate=0.05`, `scale_pos_weight=2.77`, `max_depth=4`, `colsample_bytree=0.8`.

### Benchmark Results (30% Stratified Test Partition)

| Model | ROC-AUC | Recall (Churn) | Precision | F1-Score | Accuracy | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** (Selected) | **0.852** | **0.784** | **0.558** | **0.652** | **0.781** | **0.137** |
| **XGBoost** | 0.850 | 0.748 | 0.554 | 0.637 | 0.782 | 0.139 |
| **Logistic Regression** | 0.859 | 0.837 | 0.518 | 0.640 | 0.751 | 0.158 |

> **Evaluation Decision:** In customer retention, **Recall** is prioritized over raw accuracy. The financial cost of a **False Negative** (losing a recurring customer due to undetected risk) drastically exceeds the marginal cost of a **False Positive** (offering an unnecessary loyalty perk).

---

## 🔍 SHAP Model Explainability

Explainability is implemented using authentic validation test data rather than synthetic samples:
- **Global Feature Importance:** Identifies macro churn drivers across the portfolio (Month-to-month contracts, low tenure, lack of technical support, and high monthly charges).
- **Local Waterfall Breakdown:** Generates dynamic positive and negative force contributions for every individual customer scoring request.

---

## 👥 2x2 Customer Value vs. Risk Segmentation

Customers are categorized across a 2x2 matrix defined by **Account Value** (Monthly & Total Spend) and **Predicted Churn Probability**:

| Segment Code | Segment Name | Target Customer Profile | Strategic Business Playbook |
| :--- | :--- | :--- | :--- |
| **HV_HR** | **VIP Retention Priority** | High Spend ($\ge \$70$/mo), High Churn Risk ($\ge 30\%$) | **P1 Critical:** Dedicated CSM outreach, 15% discount on 1-year contract lock-in, free 12-month security bundle. |
| **HV_LR** | **Core Loyalists** | High Spend, Low Churn Risk ($< 30\%$) | **P3 Nurture:** VIP loyalty rewards, referral incentives, early access to new device upgrades. |
| **LV_HR** | **At-Risk Entry Tier** | Standard Spend, High Churn Risk | **P2 Automated:** In-app digital discount on annual plans, $5 auto-pay bill credit, onboarding check-in. |
| **LV_LR** | **Stable Base** | Standard Spend, Low Churn Risk | **P4 Baseline:** Standard service maintenance, contextual cross-sell for Cloud Backup and Device Protection. |

---

## 🎯 Retention Recommendation Engine

The platform features a transparent, rule-based recommendation engine (`src/retention_strategy.py`) that returns:
1. **Risk Level & Score** (Low, Medium, High).
2. **Primary Risk Triggers** (e.g., month-to-month contract, early lifecycle, no tech support).
3. **Prescribed Action & Execution Steps**.
4. **Explicit Business Rationale** (*Why this action was selected*).
5. **Urgency Priority & Expected Impact**.

---

## 🖥️ Interactive Streamlit Dashboard

The web dashboard (`app/app.py`) provides 5 dedicated views:
1. **📊 Executive Overview:** Portfolio-level KPIs, monthly revenue at risk, churn distribution donuts, and contract/tenure breakdown charts.
2. **🎯 Customer Risk Predictor:** Interactive 3-column input form with **1-click Customer Persona Presets** (e.g. *High-Risk Fiber Streamer*, *Loyal VIP*), real-time churn gauges, SHAP waterfall charts, and tailored strategy cards.
3. **👥 Customer Segmentation:** Interactive 2x2 scatter quadrant visualization, revenue-at-risk breakdown table, and segment playbooks.
4. **📈 Churn Analytics:** Multi-dimensional churn rate breakdowns by Contract, Internet Service, Payment Method, Tech Support, and Demographics.
5. **🤖 Model Insights:** Interactive ROC curves, Precision-Recall curves, classification threshold sliders, live confusion matrices, and global SHAP importance bars.

---

## 📁 Project Directory Structure

```
customer-retention-intelligence/
│
├── app/
│   ├── app.py                         # Streamlit application dashboard
│   ├── components/
│   │   ├── charts.py                  # Reusable Plotly interactive chart builders
│   │   ├── metrics.py                 # KPI card & risk badge renderers
│   │   └── recommendations.py         # UI card renderer for retention plays
│   └── styles.css                     # Custom dark-mode design system
│
├── data/
│   └── Telco_Customer_Churn.csv       # Dataset (7,043 records)
│
├── models/
│   ├── logistic_model.pkl             # Trained Logistic Regression pipeline
│   ├── rf_model.pkl                   # Tuned Random Forest pipeline
│   ├── xgb_model.pkl                  # Tuned XGBoost pipeline
│   ├── model_metrics.json             # Precomputed test evaluation benchmarks
│   └── shap_test_data.pkl             # Authentic test-set SHAP data
│
├── notebooks/
│   └── customer_retention_analysis.ipynb  # 14-section comprehensive analysis notebook
│
├── src/
│   ├── __init__.py
│   ├── config.py                      # Central configuration & thresholds
│   ├── data_processing.py             # Data loading & ColumnTransformer
│   ├── feature_engineering.py         # Derived features (TenureGroup, ServiceCount)
│   ├── model_training.py              # Reproducible training & evaluation CLI
│   ├── prediction.py                  # Single customer & batch scoring engine
│   ├── segmentation.py                # 2x2 Value vs. Risk matrix framework
│   └── retention_strategy.py          # Rule-based retention recommendation engine
│
├── reports/
│   └── churn_summary_stats.json       # Aggregate portfolio summary metrics
│
├── README.md                          # Project documentation
├── requirements.txt                   # Pinned runtime dependencies
└── .gitignore                         # Standard Python/IDE ignore list
```

---

## 🛠️ Tech Stack

- **Language:** Python 3.11+
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn, XGBoost, Joblib
- **Explainability:** SHAP (TreeExplainer, LinearExplainer)
- **Interactive Visualizations:** Plotly Express / Graph Objects, Matplotlib, Seaborn
- **Dashboard & UI:** Streamlit, Custom HTML/CSS

---

## ⚡ Quickstart: How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/customer-retention-intelligence.git
cd customer-retention-intelligence
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. (Optional) Re-train Machine Learning Models & Generate Artifacts
```bash
python -m src.model_training
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app/app.py
```
Open your browser at `http://localhost:8501`.

---

## 💡 Strategic Business Recommendations

Based on the empirical findings:
1. **Contract Lock-in Incentives:** Month-to-month contracts account for **80%+ of all churn**. Implementing a 15% discount on annual commitments will dramatically lower portfolio attrition.
2. **First-Year Onboarding Program:** Churn is heavily front-loaded in months 1–12. Automated customer check-ins during months 1, 3, and 6 will improve early retention.
3. **Bundle Technical Support with Fiber:** Fiber optic subscribers experience elevated churn due to setup hurdles. Bundling complimentary Tech Support and Online Security directly neutralizes this friction.
4. **Incentivize Auto-Pay:** Electronic check payers churn at 45.3%. Offering a $5/month bill credit for automated bank or credit card payments reduces billing-related churn.

---

## 🔮 Limitations & Future Roadmap

- **Time-Series / Survival Analysis:** Integrating Cox Proportional Hazards or Kaplan-Meier survival curves to estimate customer lifetime probabilities over time.
- **Dynamic Pricing Elasticity:** Modeling discount sensitivity to find the optimal minimal incentive required to retain each customer.
- **CRM / Webhook Integration:** Connecting model scoring directly into Salesforce / HubSpot APIs for automatic support ticket creation.

---

## 📄 License
This project is open-source under the MIT License.
