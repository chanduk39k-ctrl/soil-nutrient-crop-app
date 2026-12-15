"""End-to-end FastAPI endpoint tests using TestClient."""

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from api.main import app


client = TestClient(app)


def test_health_and_schema_endpoints():
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    res_schema = client.get("/api/schema")
    assert res_schema.status_code == 200
    body = res_schema.json()
    assert "N" in body["features"]
    assert "Black Soil / Black Cotton Soil" in body["soil_types"]
    assert "Deccan Plateau" in body["regions"]
    assert "% VWC" in body["moisture_units"]


def test_train_evaluate_and_predict_endpoints(tmp_path: Path, monkeypatch):
    import api.main as api_main
    from ml.dataset import generate_reference_dataset

    mini_csv = tmp_path / "api_test_dataset.csv"
    generate_reference_dataset(output_path=mini_csv, samples_per_crop=20, seed=19)
    temp_artifacts = tmp_path / "artifacts"

    monkeypatch.setattr(api_main, "ARTIFACTS_DIR", temp_artifacts)
    monkeypatch.setattr(api_main, "DEFAULT_DATASET_PATH", mini_csv)

    res_train = client.post("/api/models/train", json={"random_state": 19})
    assert res_train.status_code == 200
    eval_data = res_train.json()
    assert eval_data["status"] == "trained"
    assert eval_data["best_model_key"] in eval_data["models"]

    res_eval = client.get("/api/models/evaluation")
    assert res_eval.status_code == 200
    assert res_eval.json()["status"] == "trained"

    res_pred = client.post(
        "/api/predict",
        json={
            "N": 118,
            "P": 46,
            "K": 60,
            "pH": 7.4,
            "soil_type": "Black Soil / Black Cotton Soil",
            "location_text": "Nagpur, Maharashtra",
            "moisture": 36,
            "moisture_unit": "% VWC",
        },
    )
    assert res_pred.status_code == 200
    pred = res_pred.json()
    assert pred["predicted_crop"]
    assert pred["disclaimer"]
    assert len(pred["ranked_candidates"]) >= 1

    # Invalid pH returns 422 validation error
    res_bad = client.post("/api/predict", json={"N": 80, "P": 40, "K": 40, "pH": 18.0})
    assert res_bad.status_code == 422


def test_report_extract_endpoint_rejects_bad_ext_and_accepts_png():
    bad = client.post(
        "/api/reports/extract",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 400

    img = Image.new("RGB", (600, 260), color="white")
    d = ImageDraw.Draw(img)
    d.text((20, 30), "Nitrogen: 90 kg/ha\nPhosphorus: 40 kg/ha\nPotassium: 50 kg/ha\npH: 6.5", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    ok = client.post(
        "/api/reports/extract",
        files={"file": ("report.png", buf.getvalue(), "image/png")},
    )
    assert ok.status_code == 200
    assert ok.json()["filename"] == "report.png"
