"""Run: python -m uvicorn api.main:app"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.schemas import Assessment, Event
from src.models.predict import assess, load_bundle


@asynccontextmanager
async def lifespan(app):
    app.state.bundle = load_bundle()  # once, at startup
    yield


app = FastAPI(title="SIMGuard", description="Trained on synthetic data. Not for real decisions.", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.bundle["version"]}


@app.post("/api/v1/fraud/assess")
def assess_event(event: Event) -> Assessment:
    return assess(event.model_dump(), app.state.bundle)
