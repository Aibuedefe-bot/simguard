# Experiments

Validation data: 100,000 rows, 1.00% fraud. Synthetic data.

## H6 ablation (logistic_regression)

| Run | PR-AUC | Recall at 0.1% FPR |
|---|---|---|
| SIM only | 0.9333 | 0.8240 |
| SIM and device | 0.9716 | 0.9370 |
| SIM, device and OTP | 1.0000 | 1.0000 |
| All features | 1.0000 | 1.0000 |
| All, without Hours_Since_SIM_Replacement | 1.0000 | 1.0000 |
| All, without SIM_Replacement_Count_12M | 1.0000 | 1.0000 |
| All, without the account columns | 1.0000 | 1.0000 |

## Label shuffle: should fall to about 0.01

| Run | PR-AUC | Recall at 0.1% FPR |
|---|---|---|
| logistic_regression, shuffled labels | 0.0100 | 0.0011 |
| xgboost, shuffled labels | 0.0098 | 0.0021 |

## Imbalance handling (XGBoost, SIM and device columns only)

| Run | PR-AUC | Recall at 0.1% FPR |
|---|---|---|
| No change | 0.9730 | 0.9270 |
| Class weights | 0.9722 | 0.9250 |
| SMOTENC to 1:10 | 0.9703 | 0.9160 |
