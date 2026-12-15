"""FastAPI backend serving ML training, evaluation, OCR/PDF extraction, and prediction endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import PredictionRequest, TrainRequest
from ml.config import (
    AGRONOMIC_DISCLAIMER,
    CLIMATE_ZONES,
    FEATURE_SPECS,
    MOISTURE_UNIT_SPECS,
    MOISTURE_UNITS,
    REGIONS,
    SEASONS,
    SOIL_TEXTURES,
    SOIL_TYPES,
)
from ml.dataset import DATA_DIR, DEFAULT_DATASET_PATH, normalize_dataset_frame
from ml.pipeline import (
    ARTIFACTS_DIR,
    MODEL_CATALOG,
    load_evaluation_report,
    train_and_evaluate,
)
from ml.predictor import predict_crop
from ocr_parser.parser import extract_and_parse_report

UPLOADS_DIR = DATA_DIR / "uploads"
SAMPLES_DIR = DATA_DIR / "samples"

app = FastAPI(
    title="Soil-Nutrient-Aware Crop Recommendation API",
    version="1.0.0",
    description=(
        "Leakage-free ML framework and OCR/PDF report parser for soil-nutrient-aware "
        "crop recommendation with soil type, moisture, and regional context."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _list_available_datasets() -> list[dict[str, Any]]:
    datasets: list[dict[str, Any]] = []
    if DEFAULT_DATASET_PATH.exists():
        datasets.append(
            {
                "name": DEFAULT_DATASET_PATH.name,
                "label": "Reference Multi-Region Soil & Crop Dataset",
                "source": "built-in",
            }
        )
    if UPLOADS_DIR.exists():
        for csv_path in sorted(UPLOADS_DIR.glob("*.csv")):
            datasets.append(
                {
                    "name": csv_path.name,
                    "label": f"Uploaded: {csv_path.name}",
                    "source": "uploaded",
                }
            )
    return datasets


def _resolve_dataset_path(dataset_name: str | None) -> Path:
    if not dataset_name or dataset_name == DEFAULT_DATASET_PATH.name:
        return DEFAULT_DATASET_PATH
    candidate = UPLOADS_DIR / Path(dataset_name).name
    if candidate.exists():
        return candidate
    direct = DATA_DIR / Path(dataset_name).name
    if direct.exists():
        return direct
    raise FileNotFoundError(f"Dataset '{dataset_name}' was not found.")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    report = load_evaluation_report(ARTIFACTS_DIR)
    return {
        "status": "ok",
        "models_trained": report is not None,
        "best_model_key": report.get("best_model_key") if report else None,
        "dataset": report.get("dataset") if report else None,
    }


@app.get("/api/schema")
def get_domain_schema() -> dict[str, Any]:
    sample_reports = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg"}:
                sample_reports.append({"name": p.name, "format": p.suffix.lstrip(".").upper()})

    return {
        "features": {k: v.to_dict() for k, v in FEATURE_SPECS.items()},
        "soil_types": SOIL_TYPES,
        "regions": REGIONS,
        "soil_textures": SOIL_TEXTURES,
        "seasons": SEASONS,
        "climate_zones": CLIMATE_ZONES,
        "moisture_units": MOISTURE_UNITS,
        "moisture_unit_specs": MOISTURE_UNIT_SPECS,
        "model_catalog": MODEL_CATALOG,
        "disclaimer": AGRONOMIC_DISCLAIMER,
        "datasets": _list_available_datasets(),
        "sample_reports": sample_reports,
    }


@app.get("/api/models/evaluation")
def get_model_evaluation() -> dict[str, Any]:
    report = load_evaluation_report(ARTIFACTS_DIR)
    if report is None:
        return {
            "status": "untrained",
            "message": (
                "No trained models or evaluation metrics exist yet. Trigger training on the "
                "reference dataset or upload a labeled CSV dataset to compute real held-out test metrics."
            ),
            "best_model_key": None,
            "models": {},
        }
    return report


@app.post("/api/models/train")
def train_models(req: TrainRequest | None = None) -> dict[str, Any]:
    body = req or TrainRequest()
    try:
        dataset_path = _resolve_dataset_path(body.dataset_name)
        report = train_and_evaluate(
            dataset_path=dataset_path,
            artifacts_dir=ARTIFACTS_DIR,
            random_state=body.random_state,
        )
        return report
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}") from exc


@app.post("/api/datasets/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    train_immediately: bool = Form(default=True),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv dataset files are supported.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    target_path = UPLOADS_DIR / safe_name
    content = await file.read()
    target_path.write_bytes(content)

    try:
        raw_df = pd.read_csv(target_path)
        norm_df = normalize_dataset_frame(raw_df)
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid dataset schema: {exc}") from exc

    if len(norm_df) < 30 or norm_df["crop"].nunique() < 2:
        target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="Dataset must contain at least 30 valid rows and 2 distinct crop classes.",
        )

    evaluation = None
    if train_immediately:
        evaluation = train_and_evaluate(dataset_path=target_path, artifacts_dir=ARTIFACTS_DIR)

    return {
        "uploaded_dataset": safe_name,
        "rows": int(len(norm_df)),
        "crops": int(norm_df["crop"].nunique()),
        "trained": bool(train_immediately),
        "evaluation": evaluation,
    }


@app.post("/api/reports/extract")
async def extract_soil_report(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")
    ext = Path(file.filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".pdf"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a JPG, PNG, or PDF soil test report.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        return extract_and_parse_report(file_bytes, file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to extract soil report: {exc}") from exc


@app.post("/api/reports/samples/{sample_name}/extract")
def extract_sample_report(sample_name: str) -> dict[str, Any]:
    sample_path = SAMPLES_DIR / Path(sample_name).name
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample report '{sample_name}' not found.")
    return extract_and_parse_report(sample_path.read_bytes(), sample_path.name)


@app.get("/api/reports/samples/{sample_name}")
def download_sample_report(sample_name: str):
    sample_path = SAMPLES_DIR / Path(sample_name).name
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample report '{sample_name}' not found.")
    return FileResponse(sample_path)


@app.post("/api/predict")
def run_prediction(req: PredictionRequest) -> dict[str, Any]:
    try:
        return predict_crop(
            payload=req.model_dump(),
            model_key=req.model_key,
            artifacts_dir=ARTIFACTS_DIR,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/")
    def serve_spa_index():
        return FileResponse(FRONTEND_DIST / "index.html")
else:
    @app.get("/")
    def root_status() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "soil-nutrient-crop-api",
            "health": "/api/health",
            "docs": "/docs",
        }
