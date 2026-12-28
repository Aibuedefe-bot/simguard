# Hypotheses H1 to H5

Training rows only: 300,000 rows, 1.00% fraud. H6 is in `model_comparison.md`.
Supported means Cliff's delta is at least 0.33 in the expected direction.

| Hypothesis | Column | Median legit | Median fraud | Cliff's delta | Verdict |
|---|---|---|---|---|---|
| H1 recent SIM replacement | `Hours_Since_SIM_Replacement` | 1,852 | 60 | -0.998 | supported |
| H2 frequent replacements | `SIM_Replacement_Count_12M` | 0 | 2 | +0.681 | supported |
| H3 new device activity | `Device_IMEI_Change` | 0 | 1 | +0.580 | supported |
| H3 new device activity | `Device_Change_Count_30D` | 0 | 0 | -0.004 | not supported |
| H3 new device activity | `New_Device_Login` | 0 | 1 | +0.551 | supported |
| H4 OTP failures and bursts | `Failed_OTP_Attempts` | 1 | 5 | +0.914 | supported |
| H4 OTP failures and bursts | `SMS_OTP_Count` | 5 | 18 | +0.995 | supported |
| H4 OTP failures and bursts | `OTP_Request_Velocity` | 3 | 10 | +0.955 | supported |
| H5 unusual transactions | `UPI_Transaction_Velocity` | 6 | 15 | +0.953 | supported |
| H5 unusual transactions | `UPI_Amount_Last_24H` | 5,030 | 32,327 | +0.946 | supported |
| H5 unusual transactions | `Beneficiary_Added_Last_24H` | 0 | 2 | +0.816 | supported |
| H5 unusual transactions | `New_Beneficiary_Count` | 0 | 2 | +0.823 | supported |
| H5 unusual transactions | `Large_Transaction_Flag` | 0 | 1 | +0.487 | supported |

The data is synthetic, so a supported hypothesis only shows how the generator was written.
