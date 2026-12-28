# Decisions

| Decision | Choice | Reason |
|---|---|---|
| Prediction point | Account access after a SIM replacement | SIM, device and OTP signals exist, and there is still time to act |
| Row meaning | One row is one customer snapshot | `Customer_ID` is unique and there are no dates |
| Error costs | 1 missed fraud = 50 false alarms | Assumption. 10:1 and 100:1 are also reported in `reports/thresholds.md` |
| Medium-risk threshold | 1 / (1 + 50) = 0.0196 | Flagging above this gives the lowest expected cost when probabilities are calibrated |
| High-risk threshold | 0.5 | Judgement: hold only when fraud is more likely than not |
| Final model | Logistic regression | Ties the tree models on all features, and is simpler and easier to explain |
| Near-perfect scores | Report them, and add a SIM and device only experiment | With all features, models cannot be told apart |
| Imbalance | Class weights for logistic regression, then calibration | On XGBoost, neither class weights nor SMOTENC beat doing nothing |
| `Customer_Segment` | Dropped | Fraud rates match across segments (about 1%), but the model still treated them differently. The score did not change without it |
| `Telecom_Circle` | Dropped | No signal, and region is a fairness risk |
| Engineered features | None kept | None improved the full model. The best added 0.003 PR-AUC to the limited one |
| Outliers | Kept | Removing `SMS_OTP_Count` outliers alone would delete 96.9% of fraud |
| Dashboard content | No money saved, timeline, or countries | The data has no confirmed losses, dates or country of origin. The page shows how well the model separates the groups, and the warning signs, instead |
| Database | None | Not needed for one fixed CSV. PostgreSQL is future work. MLflow keeps its own small local file, `mlflow.db` |
