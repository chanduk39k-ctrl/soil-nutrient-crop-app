---
title: Soil Nutrient Crop API
emoji: 🌱
colorFrom: green
colorTo: emerald
sdk: docker
app_port: 8000
pinned: false
---

# Soil-Nutrient-Aware Machine Learning Framework for Intelligent Crop Recommendation

A full-stack, leakage-free machine learning and OCR/PDF soil-report analysis web application built with **FastAPI**, **scikit-learn**, **PyPDF / Windows & RapidOCR / Tesseract**, and **React + Vite + Tailwind CSS**.

---

## 1. Project Architecture & Mapping to Paper Components

| Project Paper Section | Codebase Component | Responsibilities |
| :--- | :--- | :--- |
| **Domain Schema, Units & Guardrails** | `ml/config.py` | Defines required core inputs (`N`, `P`, `K`, `pH`), Soil Types (`Red Soil`, `Black Soil / Black Cotton Soil`, `Alluvial Soil`, `Laterite Soil`, `Sandy Loam`, `Clay Loam`, `Other / Custom`), Geographical Regions (`Deccan Plateau`, `Indo-Gangetic Plain`, `Southern Peninsular`, `Western Ghats & Konkan`, etc.), Soil Moisture explicit units (`% VWC`, `% Gravimetric`, `kPa (Tension)`), plausible bounds, and agronomic disclaimers. |
| **Dataset Ingestion & Normalization** | `ml/dataset.py` | Normalizes CSV schemas, column aliases, soil-type synonyms (e.g., *Vertisol* / *Regur* → *Black Soil / Black Cotton Soil*), regional keyword mappings, and builds the multi-region reference dataset (`data/sample_soil_crop_dataset.csv`, 2,240 rows across 14 crops). |
| **Anti-Leakage Preprocessing & 5-Model Lab** | `ml/pipeline.py` | Partitions raw data into **70% Train / 15% Validation / 15% Held-Out Test** *before* fitting any `SimpleImputer`, `StandardScaler`, or `OneHotEncoder(handle_unknown="ignore")`. Trains and calibrates 5 classifiers (`Decision Tree`, `Random Forest`, `SVM (RBF)`, `K-Nearest Neighbours`, `Gradient-Boosted Trees`), computes permutation feature importance on Validation, and reports held-out Accuracy, Precision, Recall, F1, Macro-F1, Confusion Matrix, and **Subgroup Breakdowns by Soil Type and Region**. |
| **Inference, OOD & Caveat Engine** | `ml/predictor.py` | Validates core inputs, preserves explicit moisture units (preventing silent unit conflation), flags missing/unseen soil types & regions without blocking core predictions, and emits generalization caveats + decision-support disclaimers. |
| **Soil Report OCR & PDF Extraction** | `ocr_parser/engine.py`, `ocr_parser/parser.py` | Extracts text from JPG, PNG, and digital/scanned PDF reports (`pypdf` + `PyMuPDF` when installed + `RapidOCR` / `pytesseract` / native `Windows.Media.Ocr`), parses N, P, K, pH, EC, OC, moisture (with unit detection), soil type, texture, location, and season with confidence tags and unit conversions (`ppm → kg/ha`, `P2O5 → P`, `K2O → K`, `µS/cm → dS/m`). |
| **REST API & Static Serving** | `api/main.py`, `api/schemas.py` | Exposes `/api/schema`, `/api/models/evaluation`, `/api/models/train`, `/api/datasets/upload`, `/api/reports/extract`, `/api/predict`, and serves built frontend assets (`frontend/dist/`). |
| **Precision-Agriculture UI** | `frontend/src/` | Interactive 3-tab workbench: **Soil Report & Input Studio** (with mandatory Extracted Values Review & Edit step), **Crop Recommendation & Insights**, and **Model Comparison & Evaluation Lab**. |

---

## 2. Strict Anti-Leakage & Soil-Context Methodology

1. **Split Before Preprocessing**: `train_test_split(..., stratify=y)` divides the dataset into Train (70%), Validation (15%), and Held-Out Test (15%) *before* any statistics are computed.
2. **Unified Pipeline**: Numeric features (`N`, `P`, `K`, `pH`, `EC`, `OC`, `moisture`, `temperature`, `rainfall`) pass through `SimpleImputer(strategy="median")` → `StandardScaler()`. Categorical features (`soil_type`, `region`, `soil_texture`, `season`, `climate_zone`) pass through `SimpleImputer(strategy="constant", fill_value="Unknown")` → `OneHotEncoder(handle_unknown="ignore")`.
3. **Probability Calibration & Fair Model Selection**: Each classifier pipeline is calibrated via 3-fold `CalibratedClassifierCV(..., method="sigmoid")` strictly inside the training split. Model selection (`best_model_key`) and permutation feature importances are computed on the **Validation** split so the **Test** split remains completely untouched for final evaluation.
4. **Explicit Soil Moisture Unit Handling**: Moisture inputs support `% VWC`, `% Gravimetric`, and `kPa (Tension)`. Only `% VWC` maps directly onto the model's numerical `% VWC` feature; `% Gravimetric` and `kPa (Tension)` readings are preserved in the input summary with an explicit warning (`MOISTURE_UNIT_NOT_CONFLATED`) rather than silently conflating incompatible physical units.
5. **Non-Blocking Optional Context & Caveats**: Predictions succeed whenever core `N`, `P`, `K`, and `pH` are valid, while missing or out-of-distribution `soil_type`, `region`, or `moisture` trigger explicit warnings and regional/soil-group transferability caveats.

---

## 3. Verified Package Versions Used

### Python Backend (`.venv`, Python 3.14.2)
- `fastapi==0.168.0`
- `uvicorn==0.56.0`
- `pydantic==2.14.4`
- `python-multipart==0.0.34`
- `scikit-learn==1.10.0`
- `pandas==3.1.2`
- `numpy==2.5.5`
- `scipy==1.18.1`
- `joblib==1.6.0`
- `pypdf==7.3.1`
- `pillow==13.0.0`
- `pytest==9.2.0`
- `httpx==0.29.0`

### Frontend (`frontend/`, Node v24.19.0)
- `react@^18.3.1`, `react-dom@^18.3.1`
- `lucide-react@^0.468.0`
- `vite` (v7.3.8), `@vitejs/plugin-react@^4.3.4`
- `tailwindcss@^3.4.17`, `postcss@^8.4.49`, `autoprefixer@^10.4.20`

---

## 4. Setup & Running Locally

### 1) Python Environment & Model Training
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Optional: generate sample JPG/PNG/PDF soil test reports in data/samples/
.\.venv\Scripts\python.exe scripts/generate_samples.py

# Train all 5 classifiers and generate artifacts/evaluation_report.json
.\.venv\Scripts\python.exe -c "from ml.pipeline import train_and_evaluate; train_and_evaluate()"
```

### 2) Frontend Build / Dev Server
```powershell
cd frontend
npm.cmd install
npm.cmd run build   # builds dist/ (also served automatically by FastAPI at /)
```

### 3) Run Backend + Frontend
- **Single-process production preview** (serves API + built React app on `http://127.0.0.1:8000`):
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
  ```
- **Hot-reload development** (run backend on `:8000` and Vite dev server on `:5173` with `/api` proxy):
  ```powershell
  # Terminal 1:
  .\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --port 8000
  # Terminal 2:
  cd frontend; npm.cmd run dev
  ```

### 4) Dataset Setup
- By default, `ml/dataset.py` creates and uses `data/sample_soil_crop_dataset.csv`.
- You can upload any custom labeled CSV dataset via the **Model Comparison & Evaluation Lab** tab (`Upload CSV` button) or `POST /api/datasets/upload`. Required columns: `N`, `P`, `K`, `pH`, and `crop` (or common aliases like `nitrogen`, `phosphorus`, `potassium`, `label`). Optional columns (`soil_type`, `region`, `soil_texture`, `EC`, `OC`, `moisture`, `temperature`, `rainfall`, `season`, `climate_zone`) are ingested automatically when present.

---

## 5. Running Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Tests cover:
- `tests/test_validation.py`: Core NPK + pH bounds, explicit moisture unit bounds, soil-type & location/region normalization.
- `tests/test_ml_pipeline.py`: Leakage-free splitting, 5-model training & subgroup evaluation, non-blocking missing context warnings, kPa moisture non-conflation, unseen soil/region caveats.
- `tests/test_ocr_parser.py`: Report regex & unit conversions (`ppm`, `P2O5`, `µS/cm`, `cm`, `kPa`), sample PDF & PNG extraction.
- `tests/test_api.py`: End-to-end FastAPI `/api/health`, `/api/schema`, `/api/models/train`, `/api/models/evaluation`, `/api/predict`, and `/api/reports/extract` endpoints.
