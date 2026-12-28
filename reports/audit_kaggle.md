# Audit: telecom_sim_swap_dataset.csv

- Rows: 500,000. Columns: 25.
- Fraud: 5,000 (1.000%).
- Fully duplicated rows: 0.
- Missing cells: 15,000.
- Unique `Customer_ID`: 500,000.

## Columns, strongest single feature first

| Column | Unique | Missing | Min | Max | Mean legit | Mean fraud | AUC alone |
|---|---|---|---|---|---|---|---|
| Hours_Since_SIM_Replacement | 500000 | 0.0% | 0.439107 | 14649.7 | 2127 | 72.71 | 0.999 |
| SMS_OTP_Count | 35 | 0.0% | 0 | 34 | 5 | 17.98 | 0.998 |
| UPI_Transaction_Velocity | 31 | 0.0% | 0 | 30 | 6.003 | 15.03 | 0.978 |
| OTP_Request_Velocity | 23 | 0.0% | 0 | 23 | 3 | 10.04 | 0.977 |
| UPI_Amount_Last_24H | 500000 | 0.0% | 4.28738 | 152495 | 5996 | 3.607e+04 | 0.973 |
| Failed_OTP_Attempts | 16 | 0.0% | 0 | 15 | 0.9987 | 5.051 | 0.957 |
| New_Beneficiary_Count | 9 | 0.0% | 0 | 8 | 0.1005 | 2.025 | 0.916 |
| Beneficiary_Added_Last_24H | 11 | 0.0% | 0 | 10 | 0.1 | 1.955 | 0.908 |
| SIM_Replacement_Count_12M | 9 | 0.0% | 0 | 8 | 0.4008 | 1.977 | 0.840 |
| Device_IMEI_Change | 2 | 0.0% | 0 | 1 | 0.08013 | 0.6614 | 0.791 |
| New_Device_Login | 2 | 0.0% | 0 | 1 | 0.1504 | 0.7026 | 0.776 |
| Large_Transaction_Flag | 2 | 0.0% | 0 | 1 | 0.07995 | 0.5626 | 0.741 |
| Telecom_Circle | 22 | 0.0% | 0 | 21 | 10.49 | 10.64 | 0.506 |
| Recharge_Frequency_30D | 16 | 0.0% | 0 | 15 | 3.002 | 2.975 | 0.504 |
| Average_Recharge_Value_90D | 415042 | 2.0% | 19 | 4609.68 | 871 | 880.9 | 0.504 |
| Device_Change_Count_30D | 5 | 0.0% | 0 | 4 | 0.2001 | 0.1926 | 0.503 |
| KYC_Updated_Recently | 2 | 0.0% | 0 | 1 | 0.1203 | 0.1236 | 0.502 |
| Customer_Segment | 5 | 0.0% | 0 | 4 | 1.079 | 1.081 | 0.501 |
| Last_Recharge_Value | 16 | 1.0% | 19 | 3999 | 855.2 | 862.3 | 0.501 |
| Account_Age_Days | 4970 | 0.0% | 30 | 4999 | 2515 | 2521 | 0.501 |
| Roaming_Flag | 2 | 0.0% | 0 | 1 | 0.1001 | 0.0988 | 0.501 |
| Last_Recharge_Is_Missing | 2 | 0.0% | 0 | 1 | 0.009994 | 0.0106 | 0.500 |
| Avg_Recharge_Is_Missing | 2 | 0.0% | 0 | 1 | 0.02 | 0.02 | 0.500 |

Largest correlation between two features: 0.993.

## Can the label be rebuilt from the features?

Untuned models on a held-out 25%, threshold 0.5. This is a leakage check, not a result to report.

| Model | Precision | Recall | F1 | MCC | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Flag everyone | 0.010 | 1.000 | 0.020 | 0.000 | 0.500 | 0.010 |
| Flag no one | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.010 |
| Depth-3 tree | 0.972 | 0.954 | 0.963 | 0.963 | 0.977 | 0.951 |
| Gradient boosting | 0.999 | 0.998 | 0.998 | 0.998 | 1.000 | 1.000 |

Depth-3 tree:

```
|--- SMS_OTP_Count <= 13.50
|   |--- UPI_Amount_Last_24H <= 35214.13
|   |   |--- Hours_Since_SIM_Replacement <= 55.00
|   |   |   |--- class: 1
|   |   |--- Hours_Since_SIM_Replacement >  55.00
|   |   |   |--- class: 0
|   |--- UPI_Amount_Last_24H >  35214.13
|   |   |--- Hours_Since_SIM_Replacement <= 367.81
|   |   |   |--- class: 1
|   |   |--- Hours_Since_SIM_Replacement >  367.81
|   |   |   |--- class: 0
|--- SMS_OTP_Count >  13.50
|   |--- Hours_Since_SIM_Replacement <= 381.81
|   |   |--- UPI_Amount_Last_24H <= 4368.65
|   |   |   |--- class: 1
|   |   |--- UPI_Amount_Last_24H >  4368.65
|   |   |   |--- class: 1
|   |--- Hours_Since_SIM_Replacement >  381.81
|   |   |--- Hours_Since_SIM_Replacement <= 677.68
|   |   |   |--- class: 0
|   |   |--- Hours_Since_SIM_Replacement >  677.68
|   |   |   |--- class: 0
```

## Warnings

- `Hours_Since_SIM_Replacement` alone separates the classes (AUC 0.999). Check for leakage.
- `SMS_OTP_Count` alone separates the classes (AUC 0.998). Check for leakage.
- `UPI_Transaction_Velocity` alone separates the classes (AUC 0.978). Check for leakage.
- `OTP_Request_Velocity` alone separates the classes (AUC 0.977). Check for leakage.
- `UPI_Amount_Last_24H` alone separates the classes (AUC 0.973). Check for leakage.
- `Failed_OTP_Attempts` alone separates the classes (AUC 0.957). Check for leakage.
- An untuned model reaches ROC-AUC 1.0000. The label is probably a formula or a feature leaks it.
- Three yes/no questions reach ROC-AUC 0.977. Read the tree below.

## Answer by hand

- What does one row represent?
- How was the label made?
- Which columns would not exist yet at the prediction point?
