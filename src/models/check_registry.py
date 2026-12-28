"""Reload the newest registered model, retrain from config, and check both give the same scores.

Run: python -m src.models.check_registry
"""
import mlflow
import numpy as np

from src.data.load import load_raw
from src.data.split import split
from src.models.train import TRACKING_URI, build_bundle

if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)
    train, val, _ = split(load_raw())
    newest = max(mlflow.MlflowClient().search_model_versions("name='simguard-full'"), key=lambda v: int(v.version))
    tags = mlflow.get_run(newest.run_id).data.tags
    registered = mlflow.sklearn.load_model(f"models:/simguard-full/{newest.version}")
    rebuilt = build_bundle("full", train, val)
    rows = val[rebuilt["columns"]]
    gap = np.abs(registered.predict_proba(rows) - rebuilt["model"].predict_proba(rows)).max()
    print(f"simguard-full v{newest.version}, commit: {tags['git_commit']}, data: {tags['data_sha256'][:12]}...")
    print(f"Largest score difference after retraining: {gap:.2e}")
    if gap > 1e-9:
        raise SystemExit("Not reproducible")
