# Final evaluation

**The data is synthetic. These results show that the pipeline works, not that it catches real fraud.**

Test set: 100,000 rows, 1.00% fraud. Models flag at 0.0196, set before this test.

| Model | pr_auc | recall_at_fpr_0.1pct | recall_at_fpr_1pct | precision | recall | f1 | mcc | fp_per_100k | cost |
|---|---|---|---|---|---|---|---|---|---|
| constant (flag no one) | 0.0100 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 50,000 |
| hand-written rule | 0.5717 | 0.5690 | 0.5690 | 0.9843 | 0.5660 | 0.7187 | 0.7447 | 9 | 21,709 |
| logistic_regression, full | 1.0000 | 1.0000 | 1.0000 | 0.9990 | 1.0000 | 0.9995 | 0.9995 | 1 | 1 |
| logistic_regression, limited | 0.9752 | 0.9400 | 0.9970 | 0.6446 | 0.9940 | 0.7821 | 0.7982 | 548 | 848 |

## logistic_regression, full (simguard-full-v2)

- PR-AUC 95% interval: 1.0000 to 1.0000.
- Confusion matrix: 1000 fraud caught, 0 missed, 1 false alarms, 98,999 correctly allowed.
- If fraud were 0.1% instead of 1%, precision would be about 99.0% (now 99.9%).
- False positive rate by segment: Business 0.00%, Postpaid 0.00%, Prepaid 0.00%, Senior_Citizen 0.00%, Student 0.00%.
- False positive rate by region: 0.00% to 0.02%.
- Time to score and explain one event: 56.1 ms on this computer.

## logistic_regression, limited (simguard-limited-v2)

- PR-AUC 95% interval: 0.9689 to 0.9812.
- Confusion matrix: 994 fraud caught, 6 missed, 548 false alarms, 98,452 correctly allowed.
- If fraud were 0.1% instead of 1%, precision would be about 15.2% (now 64.5%).
- False positive rate by segment: Business 0.61%, Postpaid 0.46%, Prepaid 0.57%, Senior_Citizen 0.45%, Student 0.64%.
- False positive rate by region: 0.40% to 0.77%.
- Time to score and explain one event: 52.9 ms on this computer.
