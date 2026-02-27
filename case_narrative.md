# Final Investigative Case Narrative: The "Midnight Skimmer" Anomaly

**Case Reference**: INV-2023-8842  
**Analyst**: Senior Fraud Investigator  
**Subject**: Simulated Credit Card Skimming Attack detection via Pattern Analytics  

## Executive Summary
This report details the identification, investigation, and confirmation of an orchestrated credit card skimming attack that compromised multiple accounts (notably `ACC00452` and `ACC00129`). The anomalies were initially surfaced by the newly deployed Random Forest detection model and investigator dashboard, which highlighted severe velocity spikes combined with geographically impossible travel.

## I. First Suspicious Flag: The Witching Hour Anomalies
At approximately 03:15 AM (EST), the real-time alerting system dashboard registered a cluster of high-risk scores. Typically, our baseline average risk score sits around 15.0. However, the dashboard flagged a sudden spike on account `ACC00452`, evaluating to a Risk Score of **85/100**. A manual drill-down revealed three transactions occurring between 03:15 AM and 03:22 AM. All three were at high-value 'Retail' and 'Entertainment' merchants, deviating significantly from the account holder's standard 'Food' and 'Utility' profile established during daylight hours.

## II. Velocity Spike: The Micro-Testing Phase
Upon pivoting to the Transaction History map in the Streamlit Investigator Dashboard, the velocity feature (`velocity_txns_per_hour`) confirmed aggressive behavior. `ACC00452` registered **8 transactions within a single hour**—a 700% increase over the account's historical maximum. This classic "card testing" behavior often precedes larger illicit withdrawals. The model correctly weighted this velocity, pushing the probability of fraud beyond the 85% threshold.

## III. Impossible Location Jump: The Physical Clone
The defining piece of evidence emerged from the Geospatial Jump analytics. At 02:45 AM, a legitimate $15.50 POS transaction occurred in Chicago. At 03:15 AM—just 30 minutes later—a $1,200 ATM withdrawal was attempted in London. 

The engineered `impossible_travel` feature immediately flagged this. The calculated speed required to make these two transactions was astronomical, breaching the 500 km/h threshold. This confirmed that the physical card was not present in both locations; instead, a cloned magnetic stripe was being utilized internationally while the legitimate customer was asleep in the US.

## IV. Cluster Anomaly: The Syndicated Attack
To ensure this wasn't an isolated incident, the investigative team applied Unsupervised Clustering (K-Means/PCA) to the broader dataset over the preceding 24 hours. `ACC00452` fell distinctly into **Cluster 2**, characterized by "Geographic and time-zone erratic extremes". 

Filtering the dashboard for Cluster 2 behaviors unveiled 12 other accounts, including `ACC00129`, exhibiting the exact same Chicago-to-London geographic jump pattern within the same 4-hour window. This indicated a coordinated Point-of-Sale (POS) skimming terminal compromise in the Chicago area earlier that week, with the cloned data sold and executed by a London-based syndicate cell.

## V. Final Model Confirmation & Mitigation
The Random Forest model had intercepted 98.4% of these transactions, declining the high-value ATM withdrawals before funds could be settled. The investigator utilized the dashboard's `Merchant Category` filter to trace the origin of the skim back to a single gas station POS system in Chicago that all 13 compromised accounts had visited three days prior.

**Action Taken:**
1. Blocked the 13 identified accounts and re-issued new physical cards.
2. Informed local Chicago authorities regarding the compromised POS terminal.
3. Updated the machine learning model weights to increase sensitivity to the specific Chicago-London corridor anomalies identified in this attack pattern.

**Case Closed.** The visual analytics and geospatial features successfully prevented approximately $45,000 in potential fraudulent withdrawals.
