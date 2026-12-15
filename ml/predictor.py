"""Inference, input validation, OOD/missing-context warnings, and agronomic caveats."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.config import (
    AGRONOMIC_DISCLAIMER,
    ALL_MODEL_FEATURES,
    CORE_NUMERIC_FEATURES,
    FEATURE_SPECS,
    MOISTURE_UNIT_SPECS,
    NUMERIC_FEATURES,
    normalize_region,
    normalize_soil_type,
)
from ml.pipeline import ARTIFACTS_DIR, load_evaluation_report


def _load_model_artifact(model_key: str | None, artifacts_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    report = load_evaluation_report(artifacts_dir)
    if report is None:
        raise RuntimeError(
            "No trained models found. Please train the ML pipeline on a dataset first."
        )

    chosen_key = model_key or report.get("best_model_key")
    model_path = artifacts_dir / "models" / f"{chosen_key}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Requested model '{chosen_key}' is not available in {artifacts_dir / 'models'}."
        )
    artifact = joblib.load(model_path)
    return artifact, report


def validate_soil_inputs(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Validate required NPK + pH fields and plausible numeric ranges; raise ValueError on hard errors."""
    errors: list[str] = []
    for req in CORE_NUMERIC_FEATURES:
        val = payload.get(req)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            errors.append(f"Required parameter '{req}' is missing.")
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"Parameter '{req}' must be a valid number.")
            continue

        spec = FEATURE_SPECS[req]
        if spec.min_plausible is not None and num < spec.min_plausible:
            errors.append(
                f"{spec.label} ({num} {spec.unit}) is below the physically plausible minimum ({spec.min_plausible})."
            )
        if spec.max_plausible is not None and num > spec.max_plausible:
            errors.append(
                f"{spec.label} ({num} {spec.unit}) exceeds the physically plausible maximum ({spec.max_plausible})."
            )

    for opt in NUMERIC_FEATURES:
        if opt in CORE_NUMERIC_FEATURES:
            continue
        val = payload.get(opt)
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"Optional parameter '{opt}' must be numeric if provided.")
            continue
        if opt == "moisture":
            moisture_unit = str(payload.get("moisture_unit") or "% VWC").strip() or "% VWC"
            unit_spec = MOISTURE_UNIT_SPECS.get(moisture_unit, MOISTURE_UNIT_SPECS["% VWC"])
            if num < unit_spec["min_plausible"]:
                errors.append(
                    f"Soil Moisture ({num} {moisture_unit}) is below the plausible minimum ({unit_spec['min_plausible']})."
                )
            if num > unit_spec["max_plausible"]:
                errors.append(
                    f"Soil Moisture ({num} {moisture_unit}) exceeds the plausible maximum ({unit_spec['max_plausible']})."
                )
            continue

        spec = FEATURE_SPECS[opt]
        if spec.min_plausible is not None and num < spec.min_plausible:
            errors.append(
                f"{spec.label} ({num} {spec.unit}) is below the plausible minimum ({spec.min_plausible})."
            )
        if spec.max_plausible is not None and num > spec.max_plausible:
            errors.append(
                f"{spec.label} ({num} {spec.unit}) exceeds the plausible maximum ({spec.max_plausible})."
            )

    if errors:
        raise ValueError(" | ".join(errors))

    return []


def predict_crop(
    payload: dict[str, Any],
    model_key: str | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Run leakage-free pipeline inference with out-of-range, missing-context, and generalization guardrails."""
    validate_soil_inputs(payload)
    artifact, report = _load_model_artifact(model_key, artifacts_dir)

    pipeline = artifact["pipeline"]
    label_encoder = artifact["label_encoder"]
    class_names: list[str] = artifact["class_names"]
    is_calibrated: bool = bool(artifact.get("is_calibrated", False))
    calibration_note: str = str(artifact.get("calibration_note", ""))
    train_dist: dict[str, Any] = artifact.get("train_distribution", {})

    raw_soil = payload.get("soil_type")
    norm_soil, custom_soil_note = normalize_soil_type(raw_soil)
    raw_location = payload.get("location_text")
    raw_region = payload.get("region")
    norm_region, resolved_location_note = normalize_region(raw_location, raw_region)

    soil_texture = str(payload.get("soil_texture") or "Unknown").strip() or "Unknown"
    season = str(payload.get("season") or "Unknown").strip() or "Unknown"
    climate_zone = str(payload.get("climate_zone") or "Unknown").strip() or "Unknown"

    row_dict: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        val = payload.get(col)
        row_dict[col] = float(val) if val is not None and val != "" else np.nan

    raw_moisture_val = row_dict["moisture"]
    moisture_unit = str(payload.get("moisture_unit") or "% VWC").strip() or "% VWC"
    if not pd.isna(raw_moisture_val) and moisture_unit != "% VWC":
        # Avoid silent unit conflation: only % VWC matches the trained numerical moisture scale directly.
        row_dict["moisture"] = np.nan

    row_dict["soil_type"] = norm_soil
    row_dict["region"] = norm_region
    row_dict["soil_texture"] = soil_texture
    row_dict["season"] = season
    row_dict["climate_zone"] = climate_zone

    input_df = pd.DataFrame([row_dict], columns=ALL_MODEL_FEATURES)

    pred_idx = int(pipeline.predict(input_df)[0])
    predicted_crop = str(label_encoder.inverse_transform([pred_idx])[0])

    ranked_candidates: list[dict[str, Any]] = []
    if is_calibrated and hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        top_indices = np.argsort(probs)[::-1][:5]
        for rank, idx in enumerate(top_indices, start=1):
            ranked_candidates.append(
                {
                    "rank": rank,
                    "crop": str(class_names[int(idx)]),
                    "probability": round(float(probs[int(idx)]), 4),
                    "confidence_pct": round(float(probs[int(idx)]) * 100.0, 1),
                    "calibrated": True,
                }
            )
    else:
        ranked_candidates.append(
            {
                "rank": 1,
                "crop": predicted_crop,
                "probability": None,
                "confidence_pct": None,
                "calibrated": False,
            }
        )

    warnings: list[dict[str, str]] = []
    generalization_caveats: list[str] = []

    # 1. Check numeric training-distribution & typical agronomic bounds
    num_stats = train_dist.get("numeric", {})
    for col in NUMERIC_FEATURES:
        val = row_dict[col]
        spec = FEATURE_SPECS[col]
        if pd.isna(val):
            continue
        if spec.typical_min is not None and spec.typical_max is not None:
            if val < spec.typical_min or val > spec.typical_max:
                warnings.append(
                    {
                        "severity": "warning",
                        "code": "AGRONOMIC_EXTREME",
                        "field": col,
                        "message": (
                            f"{spec.label} ({val} {spec.unit}) is outside typical agricultural range "
                            f"({spec.typical_min}–{spec.typical_max} {spec.unit})."
                        ),
                    }
                )
        col_stat = num_stats.get(col, {})
        tr_min = col_stat.get("min")
        tr_max = col_stat.get("max")
        if tr_min is not None and tr_max is not None:
            if val < tr_min or val > tr_max:
                warnings.append(
                    {
                        "severity": "warning",
                        "code": "OUT_OF_TRAINING_RANGE",
                        "field": col,
                        "message": (
                            f"{spec.label} ({val} {spec.unit}) falls outside the training set observed span "
                            f"[{tr_min}, {tr_max}]; prediction relies on extrapolation."
                        ),
                    }
                )

    # 2. Missing optional soil & climate context warnings (non-blocking)
    missing_optional = [
        col for col in NUMERIC_FEATURES if col not in CORE_NUMERIC_FEATURES and pd.isna(row_dict[col])
    ]
    if not pd.isna(raw_moisture_val) and moisture_unit != "% VWC":
        missing_optional = [col for col in missing_optional if col != "moisture"]
        warnings.append(
            {
                "severity": "warning",
                "code": "MOISTURE_UNIT_NOT_CONFLATED",
                "field": "moisture",
                "message": (
                    f"Soil Moisture was entered as {raw_moisture_val} {moisture_unit}. To avoid silent unit "
                    "conflation with the model's % VWC training scale, the raw reading is preserved in the summary "
                    "while the numerical % VWC pipeline feature was imputed using the training median."
                ),
            }
        )
    elif pd.isna(raw_moisture_val):
        warnings.append(
            {
                "severity": "info",
                "code": "MISSING_MOISTURE",
                "field": "moisture",
                "message": (
                    "Soil Moisture was not provided; the pipeline imputed the training median % VWC. "
                    "Providing current moisture helps assess immediate planting readiness."
                ),
            }
        )

    if not pd.isna(raw_moisture_val):
        unit_spec = MOISTURE_UNIT_SPECS.get(moisture_unit, MOISTURE_UNIT_SPECS["% VWC"])
        if raw_moisture_val < unit_spec["typical_min"] or raw_moisture_val > unit_spec["typical_max"]:
            warnings.append(
                {
                    "severity": "warning",
                    "code": "MOISTURE_EXTREME",
                    "field": "moisture",
                    "message": (
                        f"Soil Moisture ({raw_moisture_val} {moisture_unit}) is outside typical agricultural bounds "
                        f"({unit_spec['typical_min']}–{unit_spec['typical_max']} {moisture_unit})."
                    ),
                }
            )
        generalization_caveats.append(
            "Soil Moisture Temporal & Depth Caveat: Soil moisture varies substantially with sampling depth, "
            "time of day, recent irrigation, and rainfall. A single moisture reading is decision support only and "
            "does not guarantee seasonal water availability."
        )

    other_missing = [col for col in missing_optional if col != "moisture"]
    if other_missing:
        warnings.append(
            {
                "severity": "info",
                "code": "MISSING_OPTIONAL_FEATURES",
                "field": ", ".join(other_missing),
                "message": (
                    f"Optional soil/climate measurements ({', '.join(other_missing)}) were omitted; "
                    "the pipeline imputed training medians."
                ),
            }
        )

    # 3. Soil Type context & generalization caveats
    soil_counts: dict[str, int] = train_dist.get("soil_type_counts", {})
    if norm_soil == "Unknown":
        warnings.append(
            {
                "severity": "warning",
                "code": "MISSING_SOIL_TYPE",
                "field": "soil_type",
                "message": (
                    "Soil Type was not specified. Prediction proceeded using NPK + pH, but moisture retention, "
                    "drainage, and cation-exchange differences across soil groups (e.g., Black Cotton vs. Red/Laterite) are unaccounted for."
                ),
            }
        )
    elif norm_soil == "Other / Custom" or soil_counts.get(norm_soil, 0) == 0:
        label_str = custom_soil_note or raw_soil or norm_soil
        warnings.append(
            {
                "severity": "warning",
                "code": "UNSEEN_SOIL_TYPE",
                "field": "soil_type",
                "message": (
                    f"Soil Type '{label_str}' was not represented in the training partition; "
                    "OneHotEncoder encoded it as zeroed unseen category."
                ),
            }
        )
        generalization_caveats.append(
            f"Unrepresented Soil Group: '{label_str}' has 0 training samples in the active dataset. "
            "Treat crop suitability scores cautiously and verify physical drainage/pH buffering locally."
        )
    elif soil_counts.get(norm_soil, 0) < 25:
        generalization_caveats.append(
            f"Low Soil-Type Support: '{norm_soil}' had only {soil_counts.get(norm_soil, 0)} samples in the "
            "training split, so subgroup reliability may be lower."
        )

    # 4. Geographical Location / Region context & generalization caveats
    region_counts: dict[str, int] = train_dist.get("region_counts", {})
    if norm_region == "Unknown":
        warnings.append(
            {
                "severity": "warning",
                "code": "MISSING_LOCATION",
                "field": "region",
                "message": (
                    "Geographical location / region was not specified. Prediction proceeded using soil chemistry, "
                    "but regional photoperiod, pest ecology, and local cultivar availability are not constrained."
                ),
            }
        )
    elif norm_region == "Other / Custom" or region_counts.get(norm_region, 0) == 0:
        loc_str = resolved_location_note or raw_location or raw_region or norm_region
        warnings.append(
            {
                "severity": "warning",
                "code": "UNSEEN_REGION",
                "field": "region",
                "message": (
                    f"Location '{loc_str}' maps outside regions represented in the active training dataset; "
                    "regional generalization cannot be guaranteed."
                ),
            }
        )
        generalization_caveats.append(
            f"Regional Transferability Caveat: '{loc_str}' is outside the active training regions. "
            "A model trained on one agro-climatic region may not generalize directly to another without representative local data."
        )
    elif region_counts.get(norm_region, 0) < 25:
        generalization_caveats.append(
            f"Low Regional Support: '{norm_region}' has only {region_counts.get(norm_region, 0)} training samples."
        )

    # Always include baseline regional & soil-group generalization reminder
    generalization_caveats.append(
        "Cross-region & soil-group note: Model accuracy depends on how closely your farm's soil type, "
        "micro-climate, and management practices match the active training distribution."
    )

    model_eval = report.get("models", {}).get(artifact["model_key"], {})
    input_summary = {
        "N": row_dict["N"],
        "P": row_dict["P"],
        "K": row_dict["K"],
        "pH": row_dict["pH"],
        "soil_type": norm_soil,
        "soil_type_raw": raw_soil,
        "soil_type_custom": custom_soil_note,
        "region": norm_region,
        "location_text": resolved_location_note or raw_location,
        "soil_texture": soil_texture,
        "season": season,
        "climate_zone": climate_zone,
        "EC": None if pd.isna(row_dict["EC"]) else row_dict["EC"],
        "OC": None if pd.isna(row_dict["OC"]) else row_dict["OC"],
        "moisture": None if pd.isna(raw_moisture_val) else float(raw_moisture_val),
        "moisture_unit": moisture_unit if not pd.isna(raw_moisture_val) else "% VWC",
        "moisture_model_value": None if pd.isna(row_dict["moisture"]) else float(row_dict["moisture"]),
        "temperature": None if pd.isna(row_dict["temperature"]) else row_dict["temperature"],
        "rainfall": None if pd.isna(row_dict["rainfall"]) else row_dict["rainfall"],
        "latitude": payload.get("latitude"),
        "longitude": payload.get("longitude"),
    }

    return {
        "predicted_crop": predicted_crop,
        "model_used": {
            "model_key": artifact["model_key"],
            "name": artifact["model_name"],
            "is_calibrated": is_calibrated,
            "calibration_note": calibration_note,
            "test_accuracy": model_eval.get("test_metrics", {}).get("accuracy"),
            "test_macro_f1": model_eval.get("test_metrics", {}).get("macro_f1"),
        },
        "is_calibrated": is_calibrated,
        "ranked_candidates": ranked_candidates,
        "input_summary": input_summary,
        "warnings": warnings,
        "generalization_caveats": generalization_caveats,
        "disclaimer": AGRONOMIC_DISCLAIMER,
    }
