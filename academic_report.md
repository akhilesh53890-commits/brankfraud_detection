# A Case Study on Visual Analytics of Banking Transaction Data for Fraud Pattern Identification

**Course Name / Assignment Title:** Final Data Science Capstone Project
**Date:** November 2023
**Student/Author:** [Insert Name Here]

---

## 1. Introduction
With the exponential rise in digital banking, the complexity and volume of fraudulent transactions have correspondingly surged. Financial institutions require robust, real-time mechanisms to parse through millions of transactions to differentiate legitimate behaviors from sophisticated anomalies. Visual analytics serves an indispensable role in translating abstract machine learning predictions and high-dimensional geospatial data into actionable intelligence for fraud investigators. This research focuses on blending supervised machine learning with unsupervised clustering to construct a hybrid detection mechanism.

## 2. Problem Statement
The primary challenge in modern banking fraud detection is the dual mandate of maintaining high detection recall while minimizing false positive disruptions for legitimate customers. Traditional rule-based systems generate excessive alerts, overwhelming analysts. There is a critical need to design intelligent feature engineering techniques—specifically targeting spatiotemporal leaps—and visually interpretable dashboards to empower human investigators to validate algorithmic flags efficiently.

## 3. Objectives
1. Perform robust feature engineering on banking transaction data to derive temporal velocity and geospatial anomaly scores.
2. Develop and evaluate robust predictive models (Logistic Regression vs. Random Forest) for transaction classification.
3. Discover implicit anomaly clusters using K-Means clustering and Principal Component Analysis (PCA).
4. Construct an interactive visual dashboard (Streamlit) integrating metrics and map-based money trails.
5. Provide a case narrative demonstrating practical application against a synthetic skimming attack.

## 4. Literature Review
Academic literature within the domain of financial fraud detection repeatedly highlights the superiority of ensemble methods over linear classification when handling non-linear, imbalanced datasets (e.g., Baesens et al., 2015). Furthermore, applying geospatial and temporal linkage analysis (velocity checks and Haversine distance calculations) has proven integral in isolating 'card-not-present' and skimming typologies where the geographical dislocation contradicts physical limits. Visual analytics frameworks have subsequently emerged as the necessary bridge between "black-box" models and regulatory explainability standards (Keim et al., 2008).

## 5. Data Description
To simulate realistic constraints without violating PII protocols, a synthetic dataset of 100,000 transactions was generated. The dataset encompasses timestamps, geographic coordinates, itemized transaction amounts, and categorically diverse merchants. The data is highly imbalanced, reflecting a ~5% baseline fraud rate to mimic operational thresholds.

## 6. Data Dictionary Table

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `transaction_id` | String | Unique alpha-numeric identifier for the record. |
| `account_id` | String | SHA-256 hashed anonymized customer account identifier. |
| `transaction_amount` | Float | The monetary value of the transaction in USD. |
| `transaction_time` | Datetime | The precise timestamp of the authorization attempt. |
| `merchant_id` | String | Unique identifier of the receiving merchant. |
| `merchant_category` | String | Sector classification (e.g., Retail, Food, Travel). |
| `transaction_type` | String | Channel utilized (e.g., POS, ATM, Online). |
| `customer_city` | String | Geo-location designation of the customer. |
| `latitude` / `longitude` | Float | Geographic coordinates of the transaction. |
| `device_type` | String | End-point vector (Mobile, Desktop, Tablet). |
| `is_fraud` | Integer | Binary target variable (1 = Fraud, 0 = Legitimate). |

## 7. Methodology
The research adopts the Cross-Industry Standard Process for Data Mining (CRISP-DM).
1. **Data Generation & Integrity:** Randomization injected with deliberate statistical anomalies. Account IDs hashed representing anonymization. Nulls and duplicates artificially managed.
2. **Feature Engineering:** Geospatial parsing and velocity windows derived.
3. **Exploratory Data Analysis (EDA):** Visual dissection of marginal distributions.
4. **Supervised Modeling:** Train/Test splits (80/20) with standard scaling applied.
5. **Unsupervised Learning:** Distance-based clustering isolated to K=3.

## 8. Data Cleaning
Missing values in transactions were imputed using the median distribution. Duplicate transactions injected within the simulation loop were systematically dropped to prevent data leakage and skewness during model training. Missing geospatial lag variables (first transaction per account) were padded with zero distance defaults.

## 9. Feature Engineering
Temporal sequencing was strictly enforced prior to generating:
- **Velocity Feature:** Rolling count of transactions executed under the same hashed account within a 1-hour window.
- **Geospatial Jump (Haversine):** Calculating the arc distance between consecutive coordinate pairs.
- **Impossible Travel:** A binary flag triggered if the speed required to traverse the Geospatial Jump distance exceeded 500 km/h.
- **Risk Score:** A composite heuristic metric weighting velocity, volume, and travel anomalies.

## 10. EDA and Data Visualization Techniques
Seaborn and Matplotlib operated as the primary graphical engines. Notable visualizations produced included:
- **Class Imbalance Bar Charts** proving data realism.
- **Log-Scaled Histograms** demonstrating transaction volume disparities between legitimate and illegitimate clusters.
- **Temporal Heatmaps** charting anomalous behavioral spikes against late-night hour bands.
- **Box Plot Geospatial Distances** highlighting the stark contrast in physical movement.

## 11. Modeling
Both Logistic Regression and an ensemble Random Forest (50 estimators) were constructed. Evaluated against Accuracy, Precision, Recall, and F1-Score, the non-linear Random Forest effectively parsed the complex boundaries generated by the synthetic temporal and geospatial anomalies, greatly reducing False Positives relative to the linear baseline.

## 12. Tools and Technologies Used
* **Python 3.x:** Core programming framework.
* **Pandas / NumPy:** Data manipulation and vectorization.
* **Scikit-Learn:** Machine learning pipelines, scaling, and clustering (PCA/K-Means).
* **Matplotlib / Seaborn / Plotly:** Static and interactive visual mapping overlays.
* **Streamlit:** Rapid UI dashboard deployment.

## 13. Key Findings
1. **Spatial Features are Dominant:** The binary `impossible_travel` parameter operates as the strongest leading indicator of account takeover in physical spaces.
2. **Velocity is Non-Linear:** Transaction count per hour increases the probability of fraud exponentially rather than linearly, necessitating decision trees over logistic curves.
3. **Clustering Validates Supervised Rules:** Unsupervised PCA groupings organically sorted high velocity and extreme geographic jumps into distinct behavioral segments without explicit labeling.

## 14. Impact Analysis
Deploying the investigated visual pipeline bridges the gap between opaque algorithmic flagging and human review necessity. Investigators utilizing the streamlined Streamlit dashboard inherently benefit from reduced cognitive load, visualizing the geographical trajectory and timeline rather than analyzing raw data logs, leading to expedited account freezes and lower monetary loss.

## 15. Limitations
The primary constraint involves the reliance on synthetic transaction formulation. While statistically representative, real-world data possesses higher dimensionality, subtler noise profiles, and unstructured merchant metadata that could challenge the rigid boundary logic of the `impossible_travel` heuristic (e.g., VPN usage obfuscating IP-based geography).

## 16. Future Scope
Subsequent developmental iterations should incorporate Deep Learning paradigms, specifically Long Short-Term Memory (LSTM) recurrent networks, to intrinsically capture sequential time-series patterns without explicit manual feature extraction. Additionally, ingesting streaming API data via Apache Kafka would shift the dashboard from retrospective analytics to true real-time interdiction.

## 17. Conclusion
This case study successfully engineered a comprehensive data pipeline encapsulating generation, transformation, ML-based detection, and interactive visual reporting. By isolating geographic impossibilities and temporal velocities, the architecture demonstrates a highly effective structural approach to combating modern banking fraud, translating abstract predictions into actionable investigator intelligence.
