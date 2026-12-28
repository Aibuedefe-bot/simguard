# SIMGuard

SIMGuard scores how likely it is that an account access after a SIM replacement is fraud, explains why, and suggests what to do: allow it, ask for one more check, or send it to a person.

In a SIM swap, a criminal moves your phone number to their own SIM, receives your one-time codes and gets into your accounts.

> **The data is synthetic.** This project shows a complete machine learning process. It does not show how well the model would catch real fraud.

## Results

One final test on 100,000 customers, 1% of them fraud:

| Model | PR-AUC | Fraud caught | False alarms |
|---|---|---|---|
| Hand-written rule | 0.572 | 566 of 1,000 | 9 |
| Logistic regression, SIM and device data only | 0.975 | 994 of 1,000 | 548 |
| Logistic regression, all data | 1.000 | 1,000 of 1,000 | 1 |

The last row is nearly perfect because the synthetic fraud is easy to spot. Shuffling the labels drops the score to 0.01, so it is not caused by a leak in the pipeline. See [the evaluation](reports/evaluation.md).

## Run the app

Use Python 3.11. The trained model and sample customers are included.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

## Train it yourself

Download the [Kaggle dataset](https://www.kaggle.com/datasets/karnpriyanshu/telecom-sim-swap-fraud-dataset-for-ml) (Apache 2.0, by Priyanshu Sanjita Karn) and save the CSV as `data/raw/telecom_sim_swap_dataset.csv`. Then run:

```powershell
python -m src.models.train
python -m src.evaluation.final_test
python -m pytest
```

To start the API: `python -m uvicorn api.main:app`, then open `http://127.0.0.1:8000/docs`.

## Where to look

- [Tutorial notebook](notebooks/04_model_tutorial.ipynb): training, testing and explaining the model, step by step
- [Decisions](docs/decisions.md): what was chosen and why
- `src/`: data, features, models and evaluation
- `api/` and `dashboard/`: the FastAPI service and the Streamlit app

Built with scikit-learn, XGBoost, LightGBM, SHAP, MLflow, FastAPI and Streamlit.
