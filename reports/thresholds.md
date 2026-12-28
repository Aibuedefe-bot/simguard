# Calibration, thresholds and missed fraud

50,000 validation rows that calibration did not see, 1.00% fraud. Synthetic data.

## Features: full

Mean predicted probability: 0.0102 before calibration, 0.0100 after. Actual fraud rate: 0.0100.
Brier score (lower is better): 0.00001 before, 0.00001 after.

| Missed fraud : false alarm | Threshold 1/(1+ratio) | Missed | False alarms | Cost | Lowest cost possible here |
|---|---|---|---|---|---|
| 10 : 1 | 0.0909 | 0 | 0 | 0 | 0 |
| 50 : 1 | 0.0196 | 0 | 1 | 1 | 0 |
| 100 : 1 | 0.0099 | 0 | 4 | 4 | 0 |

| Band | Rows | Fraud | Fraud rate |
|---|---|---|---|
| LOW | 49,499 | 0 | 0.00% |
| MEDIUM | 1 | 0 | 0.00% |
| HIGH | 500 | 500 | 100.00% |

Global importance, mean absolute SHAP value in log-odds: `Hours_Since_SIM_Replacement` 0.92, `SMS_OTP_Count` 0.77, `UPI_Amount_Last_24H` 0.74, `UPI_Transaction_Velocity` 0.63, `OTP_Request_Velocity` 0.59, `Failed_OTP_Attempts` 0.51, `New_Device_Login` 0.30, `SIM_Replacement_Count_12M` 0.28.

### Fraud not placed in the HIGH band (0), lowest score first

```
Empty DataFrame
Columns: []
Index: [Hours_Since_SIM_Replacement, SIM_Replacement_Count_12M, Device_IMEI_Change, Device_Change_Count_30D, New_Device_Login, SMS_OTP_Count, Failed_OTP_Attempts, OTP_Request_Velocity, UPI_Transaction_Velocity, UPI_Amount_Last_24H, Beneficiary_Added_Last_24H, New_Beneficiary_Count, Large_Transaction_Flag, Account_Age_Days, KYC_Updated_Recently, Roaming_Flag, Recharge_Frequency_30D, Last_Recharge_Value, Average_Recharge_Value_90D, probability]
```

## Features: limited

Mean predicted probability: 0.0196 before calibration, 0.0097 after. Actual fraud rate: 0.0100.
Brier score (lower is better): 0.00587 before, 0.00141 after.

| Missed fraud : false alarm | Threshold 1/(1+ratio) | Missed | False alarms | Cost | Lowest cost possible here |
|---|---|---|---|---|---|
| 10 : 1 | 0.0909 | 19 | 127 | 317 | 285 |
| 50 : 1 | 0.0196 | 5 | 312 | 562 | 531 |
| 100 : 1 | 0.0099 | 2 | 442 | 642 | 606 |

| Band | Rows | Fraud | Fraud rate |
|---|---|---|---|
| LOW | 49,193 | 5 | 0.01% |
| MEDIUM | 337 | 56 | 16.62% |
| HIGH | 470 | 439 | 93.40% |

Global importance, mean absolute SHAP value in log-odds: `Hours_Since_SIM_Replacement` 3.08, `SIM_Replacement_Count_12M` 0.77, `New_Device_Login` 0.70, `Device_IMEI_Change` 0.45, `Device_Change_Count_30D` 0.02.

### Fraud not placed in the HIGH band (61), lowest score first

```
                              491747   465285   61937    66776    128448   311821   448693   310499   75422    497539   355140   170011   260162   365439   346788
Hours_Since_SIM_Replacement  297.113  287.297  319.582  254.172  140.521  128.985  216.024  199.318  149.169  149.132  111.678  185.854  159.305  226.036  155.932
SIM_Replacement_Count_12M      0.000    0.000    1.000    2.000    0.000    0.000    0.000    2.000    1.000    1.000    0.000    2.000    0.000    1.000    0.000
Device_IMEI_Change             0.000    1.000    0.000    0.000    0.000    0.000    1.000    0.000    0.000    0.000    0.000    0.000    0.000    1.000    0.000
Device_Change_Count_30D        0.000    0.000    0.000    0.000    0.000    1.000    0.000    0.000    0.000    0.000    0.000    0.000    0.000    0.000    1.000
New_Device_Login               1.000    0.000    1.000    0.000    0.000    0.000    0.000    0.000    0.000    0.000    0.000    0.000    1.000    0.000    1.000
probability                    0.005    0.008    0.010    0.011    0.015    0.020    0.026    0.029    0.033    0.033    0.037    0.039    0.059    0.060    0.062
```
