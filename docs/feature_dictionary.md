# Feature dictionary

Scoring happens at account access after a SIM replacement. **Assumption:** every count and amount covers only activity before that moment. The dataset does not document this.

| Column | Meaning | Available at scoring? | Used in |
|---|---|---|---|
| `Hours_Since_SIM_Replacement` | Hours since the last swap | Yes | full, limited |
| `SIM_Replacement_Count_12M` | Swaps in 12 months; contradicts the hours column in 66% of rows | Yes | full, limited |
| `Device_IMEI_Change` | Phone changed; time window not documented | Yes | full, limited |
| `Device_Change_Count_30D` | Device changes in 30 days; no signal | Yes | full, limited |
| `New_Device_Login` | Login from a new device | Yes | full, limited |
| `SMS_OTP_Count` | OTPs sent; time window not documented | Yes, if earlier only | full |
| `Failed_OTP_Attempts` | Failed OTPs | Yes, if earlier only | full |
| `OTP_Request_Velocity` | OTP request rate | Yes, if earlier only | full |
| `UPI_Transaction_Velocity` | Payment rate | Yes, if earlier only | full |
| `UPI_Amount_Last_24H` | Amount paid in 24 hours | Yes, if earlier only | full |
| `Beneficiary_Added_Last_24H` | Payees added in 24 hours | Yes, if earlier only | full |
| `New_Beneficiary_Count` | New payees; time window not documented | Yes, if earlier only | full |
| `Large_Transaction_Flag` | Large payment; cut-off not documented | Yes, if earlier only | full |
| `Account_Age_Days`, `KYC_Updated_Recently`, `Roaming_Flag`, `Recharge_Frequency_30D`, `Last_Recharge_Value`, `Average_Recharge_Value_90D` | Account background; no signal | Yes | full |
| `Customer_ID`, `Telecom_Circle`, `Customer_Segment`, `Last_Recharge_Is_Missing`, `Avg_Recharge_Is_Missing` | Dropped, see `decisions.md` | Yes | none |

Missing recharge values are filled with the training median inside the pipeline. Logistic regression also uses `log1p` on hours and amount, and scales every column.
