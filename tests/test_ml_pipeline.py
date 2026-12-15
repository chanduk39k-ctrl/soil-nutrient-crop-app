"""Integration tests for strict anti-leakage splitting, training, calibration, and inference."""

from pathlib import Path

import pandas as pd

from ml.config import AGRONOMIC_DISCLAIMER
from ml.dataset import generate_reference_dataset
from ml.pipeline import train_and_evaluate
from ml.predictor import predict_crop


def test_leakage_free_training_and_prediction(tmp_path: Path):
    dataset_path = tmp_path / "mini_soil_dataset.csv"
    artifacts_dir = tmp_path / "artifacts"
    generate_reference_dataset(output_path=dataset_path, samples_per_crop=30, seed=7)

    report = train_and_evaluate(
        dataset_path=dataset_path,
        artifacts_dir=artifacts_dir,
        random_state=7,
    )

    assert report["status"] == "trained"
    assert report["anti_leakage_protocol"]["split_before_preprocessing"] is True
    total_rows = (
        report["anti_leakage_protocol"]["train_rows"]
        + report["anti_leakage_protocol"]["val_rows"]
        + report["anti_leakage_protocol"]["test_rows"]
    )
    assert total_rows == report["dataset"]["n_rows"]

    expected_models = {"decision_tree", "random_forest", "svm", "knn", "gradient_boosting"}
    assert set(report["models"].keys()) == expected_models

    for model_key, info in report["models"].items():
        tm = info["test_metrics"]
        assert 0.0 <= tm["accuracy"] <= 1.0
        assert 0.0 <= tm["macro_f1"] <= 1.0
        assert len(info["confusion_matrix"]["labels"]) == report["dataset"]["n_crops"]
        assert len(info["subgroup_breakdown"]["by_soil_type"]) > 0
        assert len(info["subgroup_breakdown"]["by_region"]) > 0

    # Prediction with core NPK + pH only (missing soil type, location, moisture must NOT block)
    res_core_only = predict_crop(
        {"N": 115, "P": 45, "K": 58, "pH": 7.4},
        artifacts_dir=artifacts_dir,
    )
    assert res_core_only["predicted_crop"]
    assert res_core_only["disclaimer"] == AGRONOMIC_DISCLAIMER
    codes = {w["code"] for w in res_core_only["warnings"]}
    assert "MISSING_SOIL_TYPE" in codes
    assert "MISSING_LOCATION" in codes
    assert "MISSING_MOISTURE" in codes

    # Prediction with kPa tension moisture must NOT conflate unit with % VWC
    res_kpa = predict_crop(
        {
            "N": 115,
            "P": 45,
            "K": 58,
            "pH": 7.4,
            "soil_type": "Black Cotton Soil",
            "location_text": "Nagpur, Maharashtra",
            "moisture": 220,
            "moisture_unit": "kPa (Tension)",
        },
        artifacts_dir=artifacts_dir,
    )
    kpa_codes = {w["code"] for w in res_kpa["warnings"]}
    assert "MOISTURE_UNIT_NOT_CONFLATED" in kpa_codes
    assert res_kpa["input_summary"]["moisture"] == 220.0
    assert res_kpa["input_summary"]["moisture_unit"] == "kPa (Tension)"
    assert res_kpa["input_summary"]["soil_type"] == "Black Soil / Black Cotton Soil"
    assert res_kpa["input_summary"]["region"] == "Deccan Plateau"
    assert any("sampling depth" in c.lower() for c in res_kpa["generalization_caveats"])


def test_unseen_soil_and_region_triggers_generalization_caveat(tmp_path: Path):
    dataset_path = tmp_path / "mini_soil_dataset.csv"
    artifacts_dir = tmp_path / "artifacts"
    generate_reference_dataset(output_path=dataset_path, samples_per_crop=25, seed=11)
    train_and_evaluate(dataset_path=dataset_path, artifacts_dir=artifacts_dir, random_state=11)

    res = predict_crop(
        {
            "N": 80,
            "P": 40,
            "K": 45,
            "pH": 6.5,
            "soil_type": "Volcanic Ash Andisol",
            "location_text": "Patagonia Highland",
        },
        artifacts_dir=artifacts_dir,
    )
    codes = {w["code"] for w in res["warnings"]}
    assert "UNSEEN_SOIL_TYPE" in codes
    assert "UNSEEN_REGION" in codes
    assert any("Unrepresented Soil Group" in c for c in res["generalization_caveats"])
    assert any("Regional Transferability Caveat" in c for c in res["generalization_caveats"])
