"""Production FastAPI backend for the Customer Segmentation Web Dashboard."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from segmentation_pipeline import (
    FEATURE_SETS,
    SegmentationResult,
    predict_customer_segment,
    run_segmentation,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

_CACHE: dict[tuple[int, str], SegmentationResult] = {}


def _get_result(k: int, feature_mode: str) -> SegmentationResult:
    """Return cached segmentation result or compute and cache it."""
    key = (k, feature_mode)
    if key not in _CACHE:
        save = k == 5 and feature_mode == "income_spending"
        _CACHE[key] = run_segmentation(k=k, feature_mode=feature_mode, save_artifacts=save)
    return _CACHE[key]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Pre-train and persist the default optimal K=5 model on startup."""
    _get_result(5, "income_spending")
    yield


app = FastAPI(
    title="Customer Segmentation Dashboard API",
    description="Production K-Means customer segmentation explorer and live predictor.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PredictRequest(BaseModel):
    """Payload for single-customer segment prediction."""

    age: float = Field(..., ge=10, le=100)
    annual_income: float = Field(..., ge=1, le=300)
    spending_score: float = Field(..., ge=1, le=100)
    k: int = Field(5, ge=2, le=10)
    feature_mode: Literal["income_spending", "age_income_spending"] = "income_spending"


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the interactive web dashboard HTML."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/api/segmentation")
def get_segmentation(
    k: int = Query(5, ge=2, le=10),
    feature_mode: str = Query("income_spending"),
) -> dict:
    """Return full clustering results, metrics curve, profiles, and customer records."""
    if feature_mode not in FEATURE_SETS:
        raise HTTPException(status_code=400, detail="Invalid feature_mode")

    res = _get_result(k, feature_mode)
    df = res.df_clustered
    gender_counts = df["Gender"].value_counts().to_dict()
    total = len(df)

    customers = [
        {
            "id": int(row["CustomerID"]),
            "gender": str(row["Gender"]),
            "age": int(row["Age"]),
            "income": int(row["Annual Income (k$)"]),
            "spending": int(row["Spending Score (1-100)"]),
            "cluster": int(row["Cluster"]),
            "segment": str(row["Segment"]),
        }
        for _, row in df.iterrows()
    ]

    return {
        "k": res.k,
        "feature_mode": res.feature_mode,
        "features": res.features,
        "silhouette": res.silhouette,
        "inertia": res.inertia,
        "summary": {
            "total_customers": total,
            "avg_age": round(float(df["Age"].mean()), 1),
            "avg_income": round(float(df["Annual Income (k$)"].mean()), 1),
            "avg_spending": round(float(df["Spending Score (1-100)"].mean()), 1),
            "female_count": int(gender_counts.get("Female", 0)),
            "male_count": int(gender_counts.get("Male", 0)),
        },
        "cluster_profiles": res.cluster_profiles,
        "metrics_curve": res.metrics_curve,
        "customers": customers,
    }


@app.post("/api/predict")
def predict_segment(payload: PredictRequest) -> dict:
    """Classify a new customer into the nearest cluster and return recommendations."""
    res = _get_result(payload.k, payload.feature_mode)
    return predict_customer_segment(
        result=res,
        age=payload.age,
        annual_income=payload.annual_income,
        spending_score=payload.spending_score,
    )
