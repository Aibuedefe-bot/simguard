# Model comparison

Validation data: 100,000 rows, 1.00% fraud (a random model scores PR-AUC 0.01).
Each model uses its own cheapest threshold on this same data, at 50 false alarms per missed fraud,
so precision, recall and cost are slightly optimistic. The settings are not tuned. The data is synthetic.

## Features: full

| Model | pr_auc | recall_at_fpr_0.1pct | recall_at_fpr_1pct | precision | recall | f1 | mcc | fp_per_100k | cost |
|---|---|---|---|---|---|---|---|---|---|
| constant (flag no one) | 0.0100 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 50,000 |
| hand-written rule | 0.6140 | 0.6120 | 0.6120 | 0.9760 | 0.6110 | 0.7515 | 0.7706 | 15 | 19,465 |
| logistic_regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| random_forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| xgboost | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| lightgbm | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |

## Features: limited

| Model | pr_auc | recall_at_fpr_0.1pct | recall_at_fpr_1pct | precision | recall | f1 | mcc | fp_per_100k | cost |
|---|---|---|---|---|---|---|---|---|---|
| constant (flag no one) | 0.0100 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 50,000 |
| hand-written rule | 0.5906 | 0.6120 | 0.6120 | 0.9815 | 0.4250 | 0.5932 | 0.6439 | 8 | 28,758 |
| logistic_regression | 0.9716 | 0.9370 | 0.9980 | 0.5275 | 0.9980 | 0.6902 | 0.7223 | 894 | 994 |
| random_forest | 0.9626 | 0.9000 | 0.9950 | 0.5465 | 0.9930 | 0.7050 | 0.7335 | 824 | 1,174 |
| xgboost | 0.9730 | 0.9270 | 0.9950 | 0.5925 | 0.9900 | 0.7413 | 0.7631 | 681 | 1,181 |
| lightgbm | 0.9727 | 0.9320 | 0.9930 | 0.5432 | 0.9930 | 0.7023 | 0.7313 | 835 | 1,185 |
