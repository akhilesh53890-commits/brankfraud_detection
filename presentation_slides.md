# Banking Fraud Detection Visual Analytics
## Presentation Slide Content

---

### Slide 1 – Title
* **Title:** A Case Study on Visual Analytics of Banking Transaction Data for Fraud Pattern Identification
* **Subtitle:** Applying Machine Learning & Geospatial Analytics to Secure Digital Banking
* **Presenter:** [Insert Name]
* **Date:** [Insert Date]

---

### Slide 2 – Introduction
* Unprecedented growth in transaction volume has outpaced manual review capacity.
* Fraudsters continuously evolve tactics (skimming, card-not-present, account takeovers).
* Need for analytical models bridging robust detection algorithms with human-interpretable visualizations.
* This project simulates real-world transaction data to evaluate hybrid machine learning and interactive dashboards.

---

### Slide 3 – Problem Statement
* Linear rule-based systems generate excessive "false positive" alerts, blocking legitimate customers.
* The "black-box" nature of modern AI makes it difficult for investigators to justify blocking an account.
* **Core Challenge:** How do we increase detecting true fraud (Recall) while empowering analysts with visual context to quickly verify complex spatial anomalies?

---

### Slide 4 – Objectives
* Generate a representative, imbalanced synthetic transaction dataset (100k rows).
* Engineer high-value features targeting "Geography" (distance) and "Velocity" (frequency).
* Train and evaluate Logistic Regression vs. Random Forest algorithms.
* Cluster unknown behavioral profiles using Unsupervised K-Means and PCA.
* Develop an interactive Streamlit dashboard for investigator drill-down operations.

---

### Slide 5 – Data Description
* **Volume:** 100,000 synthetic banking transactions encompassing 1,000 unique anonymized accounts.
* **Imbalance:** 95% Legitimate vs. 5% Fraud injection rate.
* **Key Demographics:** 8 major cities, 6 diverse merchant categories (Retail to Healthcare).
* **Target Variable:** `is_fraud` (Binary 0/1).
* **Security:** Account IDs undergo SHA-256 hashing conforming to PII masking protocols.

---

### Slide 6 – Feature Engineering
* **Velocity Metrics:** `velocity_txns_per_hour` measuring rapid consecutive usage indicative of card testing.
* **Transaction Day Frequency:** Averaging daily volumes to establish 'normal' behavior profiles.
* **Geospatial Processing:** Haversine formula implemented to measure arc distance between sequential coordinate pairs.
* **The "Impossible Travel" Flag:** Binary indicator triggered if travel speed between transactions breaches 500 km/h.
* **Custom Risk Score:** An aggregate heuristic combining extreme velocity and impossible bounds (Scale: 0-100).

---

### Slide 7 – EDA Findings
* **Class Constraints:** Confirmed a 1:19 fraud-to-legitimate ratio.
* **Time Dependency:** Heatmap identified pronounced fraud concentrations during typical sleeping hours (01:00 AM - 04:00 AM).
* **Correlation Outcomes:** `risk_score` and `impossible_travel` displayed the highest predictive correlation (Pearson) to the `is_fraud` target variable.
* **Missing Value Imputation:** Successful handling utilizing median interpolation to prevent training degradation.

---

### Slide 8 – Fraud Patterns
* **High-Value Bursts:** Boxplots indicate an abnormal concentration of elevated transaction amounts during compromised windows.
* **Merchant Exploitation:** Digital goods and 'Entertainment' categories suffered disproportionate attack rates due to instant liquidation value.
* **The Distance Anomaly:** Scatter plots directly visualize physical cards operating simultaneously in disparate geographic locations, validating ATM skimming behaviors.

---

### Slide 9 – Model Performance
* **Logistic Regression:**
    * Baseline accuracy achieved, but severe difficulty separating the non-linear fraud signals. Higher False Positive Rate.
* **Random Forest (Champion Model):**
    * Effectively captured the decision boundaries required for temporal and geospatial variables.
    * Drastically improved Precision and Recall.
    * **AUC-ROC:** Outperformed linear models by robustly minimizing Type I and Type II errors.
* **Confusion Matrix Result:** Demonstrated superior true-positive fraud isolation.

---

### Slide 10 – Dashboard Overview
* **Platform:** Built natively over Streamlit for dynamic python integration.
* **Investigator Use-Case:** Simplifies tabular data into visual intuition.
* **Interactive Capabilities:**
    * Risk Score slider and Merchant Dropdowns for customized alerts.
    * KPI tracking (Total Transactions, Fraud Count, Average Risk).
    * Embedded Plotly mapping for geospatial transaction spread visualization per investigated account.

---

### Slide 11 – Case Narrative
* **The "Midnight Skimmer" Attack Simulation:**
* Initial detection flagged by a Risk Score of 85.
* **Velocity Strike:** 8 transactions within a singular 60-minute window (Card Testing).
* **Geospatial Intercept:** Impossible jump occurring from Chicago to London within 30 minutes.
* Random Forest classified as 98.4% likely fraud. Account frozen instantly. Visual Analytics confirmed a broader multi-account syndicate originating from one compromised POS terminal.

---

### Slide 12 – Key Findings
* Non-linear models fundamentally outperform linear regressions when operating upon geographically engineered data.
* 'Velocity' alone is noisy, but when combined with Haversine distance tracking (*Impossible Travel*), confidence reaches > 95%.
* Unsupervised Clustering (PCA) successfully grouped high-frequency, low-amount skimming implicitly without target labels.

---

### Slide 13 – Impact
* **Efficiency:** Time-to-investigate is heavily reduced through visual mapping relative to manual log auditing.
* **Customer Friction:** Higher model precision translates directly to fewer blocked genuine customers, retaining consumer trust.
* **Monetary Savings:** Real-time geospatial tracking mitigates large-scale international withdrawals structurally before settlement.

---

### Slide 14 – Limitations
* **Synthetic Construction:** Generating data inherently lacks the chaotic, unstructured noise found in production banking databases.
* **Algorithmic Overhead:** Rendering complex geographic boundaries real-time on massive volumes induces computational latency compared to simple heuristics.
* **VPN/Proxy Obfuscation:** Does not currently account for IP-based transactions masked by global networks (solely relies on terminal geography).

---

### Slide 15 – Future Scope
* **Deep Learning Integration:** Applying Long Short-Term Memory (LSTM) recurrent networks to natively comprehend transactional sequence patterns.
* **Streaming Architecture:** Transitioning from batch historical analysis to live Apache Kafka ingestion architecture. 
* **Graph Analytics:** Utilizing Neo4j to plot community detection across interconnected fraudulent merchant networks.

---

### Slide 16 – Conclusion
* This visual analytics study verified that combining advanced spatial/temporal feature engineering with decision tree ensembles mitigates categorical fraud significantly. 
* By translating AI evaluations into interactive Streamlit dashboards, financial institutions can effectively leverage "human-in-the-loop" investigations. 
* **Questions & Discussion.**
