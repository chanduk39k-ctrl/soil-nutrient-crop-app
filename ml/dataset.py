"""Dataset generation, ingestion, schema normalization, and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    CORE_NUMERIC_FEATURES,
    NUMERIC_FEATURES,
    normalize_region,
    normalize_soil_type,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "sample_soil_crop_dataset.csv"

COLUMN_ALIASES: dict[str, str] = {
    "n": "N",
    "nitrogen": "N",
    "p": "P",
    "phosphorus": "P",
    "phosphorous": "P",
    "k": "K",
    "potassium": "K",
    "ph": "pH",
    "soil_ph": "pH",
    "ec": "EC",
    "electrical_conductivity": "EC",
    "oc": "OC",
    "organic_carbon": "OC",
    "moisture": "moisture",
    "soil_moisture": "moisture",
    "humidity": "moisture",
    "temp": "temperature",
    "temperature": "temperature",
    "rain": "rainfall",
    "rainfall": "rainfall",
    "soil": "soil_type",
    "soil_type": "soil_type",
    "soil_group": "soil_type",
    "texture": "soil_texture",
    "soil_texture": "soil_texture",
    "region": "region",
    "location": "region",
    "state": "region",
    "agro_climatic_zone": "region",
    "season": "season",
    "climate": "climate_zone",
    "climate_zone": "climate_zone",
    "crop": "crop",
    "label": "crop",
    "target": "crop",
    "recommended_crop": "crop",
}


def generate_reference_dataset(
    output_path: Path = DEFAULT_DATASET_PATH,
    samples_per_crop: int = 160,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic multi-region, multi-soil agronomic dataset for training & evaluation."""
    rng = np.random.default_rng(seed)

    # Each crop profile specifies realistic nutrient centers/spreads, soil types, and regional ecology.
    profiles: list[dict[str, Any]] = [
        {
            "crop": "Rice",
            "N": (86, 16), "P": (46, 10), "K": (42, 9), "pH": (6.3, 0.55),
            "EC": (0.45, 0.20), "OC": (0.78, 0.20), "moisture": (68, 10),
            "temperature": (26.5, 3.2), "rainfall": (1550, 320),
            "soil_types": [("Alluvial Soil", 0.55), ("Clay Loam", 0.30), ("Laterite Soil", 0.15)],
            "regions": [("Indo-Gangetic Plain", 0.45), ("Coastal & Deltaic Plains", 0.35), ("Eastern Plateau & Hills", 0.20)],
            "textures": ["Clayey", "Clay Loam", "Silty Loam"],
            "season": "Kharif (Monsoon)",
            "climate_zone": "Sub-Humid",
        },
        {
            "crop": "Wheat",
            "N": (104, 18), "P": (52, 10), "K": (44, 10), "pH": (7.0, 0.48),
            "EC": (0.40, 0.18), "OC": (0.62, 0.16), "moisture": (42, 8),
            "temperature": (19.5, 2.8), "rainfall": (520, 140),
            "soil_types": [("Alluvial Soil", 0.65), ("Clay Loam", 0.25), ("Black Soil / Black Cotton Soil", 0.10)],
            "regions": [("Indo-Gangetic Plain", 0.65), ("Central Highlands", 0.25), ("Himalayan & Sub-Himalayan", 0.10)],
            "textures": ["Loamy", "Clay Loam", "Silty Loam"],
            "season": "Rabi (Winter)",
            "climate_zone": "Sub-Humid",
        },
        {
            "crop": "Maize",
            "N": (84, 16), "P": (48, 11), "K": (36, 9), "pH": (6.4, 0.50),
            "EC": (0.35, 0.15), "OC": (0.60, 0.18), "moisture": (46, 9),
            "temperature": (24.5, 3.0), "rainfall": (780, 180),
            "soil_types": [("Red Soil", 0.45), ("Alluvial Soil", 0.35), ("Sandy Loam", 0.20)],
            "regions": [("Deccan Plateau", 0.40), ("Southern Peninsular", 0.35), ("Central Highlands", 0.25)],
            "textures": ["Loamy", "Sandy Loam"],
            "season": "Kharif (Monsoon)",
            "climate_zone": "Semi-Arid",
        },
        {
            "crop": "Cotton",
            "N": (118, 18), "P": (46, 10), "K": (58, 14), "pH": (7.4, 0.48),
            "EC": (0.65, 0.25), "OC": (0.52, 0.15), "moisture": (38, 9),
            "temperature": (29.0, 3.0), "rainfall": (720, 160),
            "soil_types": [("Black Soil / Black Cotton Soil", 0.72), ("Clay Loam", 0.18), ("Red Soil", 0.10)],
            "regions": [("Deccan Plateau", 0.55), ("Central Highlands", 0.25), ("Arid & Semi-Arid West", 0.20)],
            "textures": ["Clayey", "Clay Loam"],
            "season": "Kharif (Monsoon)",
            "climate_zone": "Semi-Arid",
        },
        {
            "crop": "Soybean",
            "N": (36, 10), "P": (60, 12), "K": (46, 10), "pH": (6.6, 0.45),
            "EC": (0.38, 0.16), "OC": (0.65, 0.16), "moisture": (45, 9),
            "temperature": (25.5, 2.8), "rainfall": (860, 180),
            "soil_types": [("Black Soil / Black Cotton Soil", 0.65), ("Clay Loam", 0.25), ("Red Soil", 0.10)],
            "regions": [("Central Highlands", 0.55), ("Deccan Plateau", 0.45)],
            "textures": ["Clay Loam", "Loamy"],
            "season": "Kharif (Monsoon)",
            "climate_zone": "Sub-Humid",
        },
        {
            "crop": "Sugarcane",
            "N": (145, 22), "P": (64, 12), "K": (92, 18), "pH": (6.9, 0.48),
            "EC": (0.55, 0.22), "OC": (0.76, 0.18), "moisture": (58, 10),
            "temperature": (28.0, 2.8), "rainfall": (1280, 260),
            "soil_types": [("Alluvial Soil", 0.50), ("Black Soil / Black Cotton Soil", 0.35), ("Clay Loam", 0.15)],
            "regions": [("Indo-Gangetic Plain", 0.45), ("Deccan Plateau", 0.35), ("Southern Peninsular", 0.20)],
            "textures": ["Loamy", "Clay Loam"],
            "season": "Perennial / Year-Round",
            "climate_zone": "Sub-Humid",
        },
        {
            "crop": "Groundnut",
            "N": (28, 9), "P": (46, 11), "K": (48, 12), "pH": (6.4, 0.45),
            "EC": (0.32, 0.14), "OC": (0.45, 0.14), "moisture": (34, 8),
            "temperature": (28.5, 2.8), "rainfall": (640, 150),
            "soil_types": [("Red Soil", 0.55), ("Sandy Loam", 0.45)],
            "regions": [("Southern Peninsular", 0.50), ("Arid & Semi-Arid West", 0.35), ("Deccan Plateau", 0.15)],
            "textures": ["Sandy Loam", "Sandy", "Loamy"],
            "season": "Kharif (Monsoon)",
            "climate_zone": "Semi-Arid",
        },
        {
            "crop": "Coffee",
            "N": (102, 16), "P": (30, 8), "K": (42, 10), "pH": (5.5, 0.42),
            "EC": (0.25, 0.10), "OC": (1.25, 0.30), "moisture": (62, 9),
            "temperature": (22.0, 2.4), "rainfall": (2100, 380),
            "soil_types": [("Laterite Soil", 0.70), ("Red Soil", 0.30)],
            "regions": [("Western Ghats & Konkan", 0.75), ("Southern Peninsular", 0.25)],
            "textures": ["Loamy", "Clay Loam"],
            "season": "Perennial / Year-Round",
            "climate_zone": "Humid Tropical",
        },
        {
            "crop": "Coconut",
            "N": (56, 14), "P": (32, 9), "K": (118, 22), "pH": (6.0, 0.55),
            "EC": (0.60, 0.25), "OC": (0.85, 0.22), "moisture": (60, 10),
            "temperature": (28.0, 2.2), "rainfall": (1950, 380),
            "soil_types": [("Laterite Soil", 0.45), ("Sandy Loam", 0.35), ("Alluvial Soil", 0.20)],
            "regions": [("Coastal & Deltaic Plains", 0.55), ("Western Ghats & Konkan", 0.45)],
            "textures": ["Sandy Loam", "Loamy"],
            "season": "Perennial / Year-Round",
            "climate_zone": "Humid Tropical",
        },
        {
            "crop": "Chickpea",
            "N": (34, 10), "P": (62, 12), "K": (58, 14), "pH": (7.1, 0.48),
            "EC": (0.42, 0.16), "OC": (0.50, 0.14), "moisture": (30, 7),
            "temperature": (20.5, 2.6), "rainfall": (420, 120),
            "soil_types": [("Black Soil / Black Cotton Soil", 0.50), ("Clay Loam", 0.30), ("Alluvial Soil", 0.20)],
            "regions": [("Central Highlands", 0.45), ("Deccan Plateau", 0.35), ("Indo-Gangetic Plain", 0.20)],
            "textures": ["Clay Loam", "Loamy"],
            "season": "Rabi (Winter)",
            "climate_zone": "Semi-Arid",
        },
        {
            "crop": "Pigeonpea",
            "N": (30, 9), "P": (52, 11), "K": (34, 9), "pH": (6.5, 0.48),
            "EC": (0.35, 0.14), "OC": (0.48, 0.14), "moisture": (36, 8),
            "temperature": (27.5, 2.6), "rainfall": (740, 160),
            "soil_types": [("Red Soil", 0.50), ("Black Soil / Black Cotton Soil", 0.50)],
            "regions": [("Deccan Plateau", 0.55), ("Eastern Plateau & Hills", 0.25), ("Central Highlands", 0.20)],
            "textures": ["Loamy", "Clay Loam"],
            "season": "Kharif (Monsoon)",
            "climate_zone": "Semi-Arid",
        },
        {
            "crop": "Bajra",
            "N": (46, 12), "P": (26, 8), "K": (30, 9), "pH": (7.6, 0.48),
            "EC": (0.75, 0.28), "OC": (0.32, 0.11), "moisture": (24, 6),
            "temperature": (31.5, 3.0), "rainfall": (380, 110),
            "soil_types": [("Sandy Loam", 0.70), ("Red Soil", 0.30)],
            "regions": [("Arid & Semi-Arid West", 0.75), ("Deccan Plateau", 0.25)],
            "textures": ["Sandy", "Sandy Loam"],
            "season": "Kharif (Monsoon)",
            "climate_zone": "Arid",
        },
        {
            "crop": "Tea",
            "N": (114, 18), "P": (34, 8), "K": (62, 13), "pH": (5.0, 0.38),
            "EC": (0.20, 0.08), "OC": (1.45, 0.32), "moisture": (66, 9),
            "temperature": (19.5, 2.8), "rainfall": (2400, 420),
            "soil_types": [("Laterite Soil", 0.65), ("Red Soil", 0.35)],
            "regions": [("Himalayan & Sub-Himalayan", 0.65), ("Western Ghats & Konkan", 0.35)],
            "textures": ["Loamy", "Silty Loam"],
            "season": "Perennial / Year-Round",
            "climate_zone": "Temperate / Montane",
        },
        {
            "crop": "Banana",
            "N": (118, 20), "P": (72, 13), "K": (132, 24), "pH": (6.5, 0.45),
            "EC": (0.48, 0.18), "OC": (0.82, 0.20), "moisture": (62, 9),
            "temperature": (27.5, 2.5), "rainfall": (1350, 260),
            "soil_types": [("Alluvial Soil", 0.50), ("Clay Loam", 0.30), ("Red Soil", 0.20)],
            "regions": [("Southern Peninsular", 0.50), ("Coastal & Deltaic Plains", 0.30), ("Deccan Plateau", 0.20)],
            "textures": ["Loamy", "Clay Loam"],
            "season": "Perennial / Year-Round",
            "climate_zone": "Humid Tropical",
        },
    ]

    rows: list[dict[str, Any]] = []
    for p in profiles:
        soil_names, soil_probs = zip(*p["soil_types"])
        reg_names, reg_probs = zip(*p["regions"])
        for _ in range(samples_per_crop):
            n_val = float(np.clip(rng.normal(*p["N"]), 5, 260))
            p_val = float(np.clip(rng.normal(*p["P"]), 4, 170))
            k_val = float(np.clip(rng.normal(*p["K"]), 5, 260))
            ph_val = float(np.clip(rng.normal(*p["pH"]), 4.0, 9.2))
            ec_val = float(np.clip(rng.normal(*p["EC"]), 0.05, 3.5))
            oc_val = float(np.clip(rng.normal(*p["OC"]), 0.10, 3.0))
            moist_val = float(np.clip(rng.normal(*p["moisture"]), 8, 92))
            temp_val = float(np.clip(rng.normal(*p["temperature"]), 8, 44))
            rain_val = float(np.clip(rng.normal(*p["rainfall"]), 120, 3800))

            soil_type = str(rng.choice(soil_names, p=soil_probs))
            region = str(rng.choice(reg_names, p=reg_probs))
            texture = str(rng.choice(p["textures"]))

            # Inject realistic ~8% missingness in optional measurements so imputer is verified
            rows.append({
                "N": round(n_val, 1),
                "P": round(p_val, 1),
                "K": round(k_val, 1),
                "pH": round(ph_val, 2),
                "soil_type": soil_type,
                "region": region,
                "soil_texture": texture if rng.random() > 0.05 else np.nan,
                "EC": round(ec_val, 2) if rng.random() > 0.10 else np.nan,
                "OC": round(oc_val, 2) if rng.random() > 0.10 else np.nan,
                "moisture": round(moist_val, 1) if rng.random() > 0.08 else np.nan,
                "temperature": round(temp_val, 1) if rng.random() > 0.05 else np.nan,
                "rainfall": round(rain_val, 1) if rng.random() > 0.05 else np.nan,
                "season": p["season"],
                "climate_zone": p["climate_zone"],
                "crop": p["crop"],
            })

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def normalize_dataset_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, categorical values, and validate required columns."""
    renamed = {}
    for col in raw_df.columns:
        key = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        if key in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[key]
        else:
            renamed[col] = str(col).strip()

    df = raw_df.rename(columns=renamed).copy()

    # Coalesce duplicate renamed columns if any
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]

    missing_required = [c for c in [*CORE_NUMERIC_FEATURES, "crop"] if c not in df.columns]
    if missing_required:
        raise ValueError(
            f"Dataset is missing required columns: {missing_required}. "
            f"Found columns: {list(df.columns)}"
        )

    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            df[col] = "Unknown"
        else:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()
            df.loc[df[col] == "", col] = "Unknown"

    df["soil_type"] = df["soil_type"].apply(lambda v: normalize_soil_type(v)[0])
    df["region"] = df["region"].apply(lambda v: normalize_region(v)[0])

    df["crop"] = df["crop"].astype(str).str.strip()
    df = df.dropna(subset=CORE_NUMERIC_FEATURES + ["crop"]).reset_index(drop=True)
    df = df[df["crop"] != ""].reset_index(drop=True)

    # Keep canonical column order + crop target
    ordered_cols = ALL_MODEL_FEATURES + ["crop"]
    return df[ordered_cols]


def load_dataset(path: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load dataset from path or generate default reference dataset if missing."""
    target_path = path or DEFAULT_DATASET_PATH
    if target_path == DEFAULT_DATASET_PATH and not target_path.exists():
        generate_reference_dataset(target_path)

    if not target_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {target_path}")

    raw_df = pd.read_csv(target_path)
    df = normalize_dataset_frame(raw_df)

    summary = {
        "dataset_name": target_path.name,
        "dataset_path": str(target_path),
        "n_rows": int(len(df)),
        "n_crops": int(df["crop"].nunique()),
        "crops": sorted(df["crop"].unique().tolist()),
        "soil_types": sorted([s for s in df["soil_type"].unique().tolist() if s != "Unknown"]),
        "regions": sorted([r for r in df["region"].unique().tolist() if r != "Unknown"]),
        "missing_rates": {
            col: round(float(df[col].isna().mean()), 4)
            for col in NUMERIC_FEATURES
        },
        "moisture_present": bool(df["moisture"].notna().any()),
        "moisture_coverage_pct": round(float(df["moisture"].notna().mean()) * 100.0, 1),
        "moisture_unit": "% VWC",
    }
    return df, summary
