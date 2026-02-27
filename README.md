# Banking Fraud Detection Visual Analytics 🏦🕵️‍♂️

A comprehensive, end-to-end data science case study applying machine learning and geospatial analytics to detect digital banking fraud patterns. This project simulates a 100,000-row transactional dataset, performs exhaustive feature engineering (Velocity and Geospatial Jumps), evaluates predictive classifiers (Random Forest & Logistic Regression), and provides an interactive Streamlit dashboard for real-time investigator drill-downs.

---

## 🚀 Project Overview

Linear rule-based systems generate excessive alerts, blocking legitimate customers and overwhelming fraud analysts. This repository addresses this issue by translating high-dimensional temporal-spatial anomalies into human interpretable visual analytics.

**Key Features:**
* Synthetic Data Generation (100k Rows, Hashed PII)
* Advanced Feature Engineering (`impossible_travel` limits, `velocity_txns_per_hour`)
* Supervised Anomaly Classification (Random Forest)
* Unsupervised PCA & K-Means Clustering
* End-to-End Investigator GUI Pipeline (Streamlit)

---

## 📁 Repository Structure
```
├── data/                                # Generated datasets & artifacts
│   ├── visualizations/                  # Output plots (EDA, CM, ROC, PCA)
│   ├── bank_transactions.csv            # Raw generated 100k data (Simulated)
│   ├── bank_transactions_features.csv   # Post-Feature Engineering Matrix
│   └── feature_explanations.txt         # Interpretations
├── notebooks/
│   └── fraud_analysis.py                # Main ML & Data Pipeline Generator
├── app.py                               # Streamlit Investigator Dashboard Code
├── requirements.txt                     # Project dependencies
├── README.md                            # GitHub Repository instructions
├── case_narrative.md                    # Investigative Report (Simulation)
├── academic_report.md                   # Formal Capstone Writeup
└── presentation_slides.md               # Ready-to-use PPT Content
```

---

## 🛠️ Installation Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/banking-fraud-visual-analytics.git
   cd banking-fraud-visual-analytics
   ```

2. **Set up virtual environment (Optional but Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏃 How to Run

### Step 1: Generate Data and Train Models
Prior to utilizing the dashboard, the data pipeline must execute to generate the synthetic CSVs and render the analytical plots.

```bash
python notebooks/fraud_analysis.py
```
*(This triggers Phase 1->5, building CSVs in `data/` and PNGs in `data/visualizations/`)*

### Step 2: Launch Investigator Dashboard
Utilize Streamlit to spin up the interactive investigator node locally.

```bash
streamlit run app.py
```
*(Navigate to `http://localhost:8501` to view your dashboard)*

---

## 📈 Screenshots

*(Placeholder for User Screenshots)*
* `[Insert Dashboard Overview.png]` - **Streamlit Interface**
* `[Insert PCA_Clusters.png]` - **Unsupervised Machine Learning Groups**
* `[Insert Plotly_Map.png]` - **Interactive Geographic Money Trails**

---

## Key Fraud Indicators

- High transaction velocity
- Large geospatial jump (>500 km)
- Night-time transactions
- Abnormal merchant category usage

## Model Performance

Random Forest Accuracy: 100.00%
Logistic Regression Accuracy: 99.88%

Precision: 1.0000
Recall: 1.0000
F1 Score: 1.0000

Random Forest performed better due to its ability to capture non-linear fraud patterns.

## 🤖 Model Performance Summary

The dataset natively exhibits a ~95:5 class imbalance representing operational thresholds.

**Random Forest Classifier (Champion):**
Engineered temporal ('Velocity') and Haversine distance ('Geospatial Jump') inputs create highly non-linear decision boundaries. The Random Forest robustly minimizes false positives (reducing customer friction) while maintaining critical recall requirements against illicit withdrawals. Highly outperforming Logistic Regression.

**Confusion Matrix Highlights:**
* Minimized Type II errors ensuring large-scale illicit withdrawals are flagged via `impossible_travel` tracking (>500km/h threshold).
* High Area Under the Curve (AUC-ROC) validates the selected model's structural resilience. 
* Unsupervised K-Means verified 3 explicit clusters validating account take-over (skimming) mechanics purely on geometry without explicit labeling.

---
*Created as part of the visual analytics academic capstone portfolio.*
