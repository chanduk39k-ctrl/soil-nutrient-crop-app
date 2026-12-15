"""Domain specifications, plausible agronomic bounds, soil types, and regional mappings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


CORE_NUMERIC_FEATURES: list[str] = ["N", "P", "K", "pH"]
OPTIONAL_NUMERIC_FEATURES: list[str] = [
    "EC",
    "OC",
    "moisture",
    "temperature",
    "rainfall",
]
NUMERIC_FEATURES: list[str] = CORE_NUMERIC_FEATURES + OPTIONAL_NUMERIC_FEATURES

CATEGORICAL_FEATURES: list[str] = [
    "soil_type",
    "region",
    "soil_texture",
    "season",
    "climate_zone",
]

ALL_MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

SOIL_TYPES: list[str] = [
    "Red Soil",
    "Black Soil / Black Cotton Soil",
    "Alluvial Soil",
    "Laterite Soil",
    "Sandy Loam",
    "Clay Loam",
    "Other / Custom",
]

SOIL_TEXTURES: list[str] = [
    "Loamy",
    "Clayey",
    "Sandy",
    "Silty",
    "Sandy Loam",
    "Clay Loam",
    "Silty Loam",
    "Unknown",
]

SEASONS: list[str] = [
    "Kharif (Monsoon)",
    "Rabi (Winter)",
    "Zaid (Summer)",
    "Perennial / Year-Round",
    "Unknown",
]

CLIMATE_ZONES: list[str] = [
    "Semi-Arid",
    "Sub-Humid",
    "Humid Tropical",
    "Arid",
    "Temperate / Montane",
    "Unknown",
]

MOISTURE_UNITS: list[str] = [
    "% VWC",
    "% Gravimetric",
    "kPa (Tension)",
]

MOISTURE_UNIT_SPECS: dict[str, dict[str, Any]] = {
    "% VWC": {
        "label": "% Volumetric Water Content (% VWC)",
        "min_plausible": 0.0,
        "max_plausible": 100.0,
        "typical_min": 10.0,
        "typical_max": 75.0,
        "note": "Direct volumetric water content (cm³/cm³ × 100). Matches the model's native training scale.",
    },
    "% Gravimetric": {
        "label": "% Gravimetric / Mass Water Content",
        "min_plausible": 0.0,
        "max_plausible": 100.0,
        "typical_min": 8.0,
        "typical_max": 65.0,
        "note": (
            "Mass-based moisture (g water / g dry soil × 100). Differs from % VWC by soil bulk density "
            "(θv = θg × ρb/ρw); kept explicit without silent unit conflation."
        ),
    },
    "kPa (Tension)": {
        "label": "Matric Potential / Soil Water Tension (kPa)",
        "min_plausible": 0.0,
        "max_plausible": 1500.0,
        "typical_min": 10.0,
        "typical_max": 200.0,
        "note": (
            "Tensiometer/suction reading in kPa (lower kPa = wetter soil; field capacity ~10–33 kPa, "
            "wilting point ~1500 kPa). Not numerically equivalent to % VWC."
        ),
    },
}

REGIONS: list[str] = [
    "Deccan Plateau",
    "Indo-Gangetic Plain",
    "Southern Peninsular",
    "Western Ghats & Konkan",
    "Central Highlands",
    "Eastern Plateau & Hills",
    "Arid & Semi-Arid West",
    "Coastal & Deltaic Plains",
    "Himalayan & Sub-Himalayan",
    "Other / Custom",
]

SOIL_TYPE_ALIASES: dict[str, str] = {
    "red": "Red Soil",
    "red soil": "Red Soil",
    "red loamy": "Red Soil",
    "red sandy": "Red Soil",
    "alfisol": "Red Soil",
    "alfisols": "Red Soil",
    "black": "Black Soil / Black Cotton Soil",
    "black soil": "Black Soil / Black Cotton Soil",
    "black cotton": "Black Soil / Black Cotton Soil",
    "black cotton soil": "Black Soil / Black Cotton Soil",
    "regur": "Black Soil / Black Cotton Soil",
    "vertisol": "Black Soil / Black Cotton Soil",
    "vertisols": "Black Soil / Black Cotton Soil",
    "alluvial": "Alluvial Soil",
    "alluvial soil": "Alluvial Soil",
    "alluvium": "Alluvial Soil",
    "inceptisol": "Alluvial Soil",
    "entisol": "Alluvial Soil",
    "laterite": "Laterite Soil",
    "laterite soil": "Laterite Soil",
    "lateritic": "Laterite Soil",
    "oxisol": "Laterite Soil",
    "sandy loam": "Sandy Loam",
    "sandy": "Sandy Loam",
    "desert soil": "Sandy Loam",
    "arid soil": "Sandy Loam",
    "clay loam": "Clay Loam",
    "clay": "Clay Loam",
    "clayey": "Clay Loam",
    "other": "Other / Custom",
    "custom": "Other / Custom",
}

LOCATION_KEYWORD_TO_REGION: dict[str, str] = {
    "deccan": "Deccan Plateau",
    "maharashtra": "Deccan Plateau",
    "vidarbha": "Deccan Plateau",
    "marathwada": "Deccan Plateau",
    "nagpur": "Deccan Plateau",
    "pune": "Deccan Plateau",
    "nashik": "Deccan Plateau",
    "aurangabad": "Deccan Plateau",
    "telangana": "Deccan Plateau",
    "hyderabad": "Deccan Plateau",
    "warangal": "Deccan Plateau",
    "punjab": "Indo-Gangetic Plain",
    "ludhiana": "Indo-Gangetic Plain",
    "amritsar": "Indo-Gangetic Plain",
    "haryana": "Indo-Gangetic Plain",
    "karnal": "Indo-Gangetic Plain",
    "uttar pradesh": "Indo-Gangetic Plain",
    "lucknow": "Indo-Gangetic Plain",
    "varanasi": "Indo-Gangetic Plain",
    "kanpur": "Indo-Gangetic Plain",
    "bihar": "Indo-Gangetic Plain",
    "patna": "Indo-Gangetic Plain",
    "indo-gangetic": "Indo-Gangetic Plain",
    "tamil nadu": "Southern Peninsular",
    "coimbatore": "Southern Peninsular",
    "madurai": "Southern Peninsular",
    "thanjavur": "Southern Peninsular",
    "karnataka": "Southern Peninsular",
    "bengaluru": "Southern Peninsular",
    "bangalore": "Southern Peninsular",
    "mysuru": "Southern Peninsular",
    "mysore": "Southern Peninsular",
    "dharwad": "Southern Peninsular",
    "andhra pradesh": "Southern Peninsular",
    "guntur": "Southern Peninsular",
    "kerala": "Western Ghats & Konkan",
    "konkan": "Western Ghats & Konkan",
    "western ghats": "Western Ghats & Konkan",
    "goa": "Western Ghats & Konkan",
    "ratnagiri": "Western Ghats & Konkan",
    "kochi": "Western Ghats & Konkan",
    "thrissur": "Western Ghats & Konkan",
    "madhya pradesh": "Central Highlands",
    "bhopal": "Central Highlands",
    "indore": "Central Highlands",
    "jabalpur": "Central Highlands",
    "central highlands": "Central Highlands",
    "chhattisgarh": "Eastern Plateau & Hills",
    "raipur": "Eastern Plateau & Hills",
    "jharkhand": "Eastern Plateau & Hills",
    "ranchi": "Eastern Plateau & Hills",
    "odisha": "Eastern Plateau & Hills",
    "bhubaneswar": "Eastern Plateau & Hills",
    "cuttack": "Eastern Plateau & Hills",
    "rajasthan": "Arid & Semi-Arid West",
    "jaipur": "Arid & Semi-Arid West",
    "jodhpur": "Arid & Semi-Arid West",
    "bikaner": "Arid & Semi-Arid West",
    "gujarat": "Arid & Semi-Arid West",
    "ahmedabad": "Arid & Semi-Arid West",
    "rajkot": "Arid & Semi-Arid West",
    "surat": "Coastal & Deltaic Plains",
    "west bengal": "Coastal & Deltaic Plains",
    "kolkata": "Coastal & Deltaic Plains",
    "coastal": "Coastal & Deltaic Plains",
    "delta": "Coastal & Deltaic Plains",
    "visakhapatnam": "Coastal & Deltaic Plains",
    "himachal": "Himalayan & Sub-Himalayan",
    "shimla": "Himalayan & Sub-Himalayan",
    "uttarakhand": "Himalayan & Sub-Himalayan",
    "dehradun": "Himalayan & Sub-Himalayan",
    "assam": "Himalayan & Sub-Himalayan",
    "guwahati": "Himalayan & Sub-Himalayan",
    "jammu": "Himalayan & Sub-Himalayan",
    "kashmir": "Himalayan & Sub-Himalayan",
    "sikkim": "Himalayan & Sub-Himalayan",
}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    required: bool
    category: str
    unit: str
    scale_note: str
    min_plausible: float | None = None
    max_plausible: float | None = None
    typical_min: float | None = None
    typical_max: float | None = None
    step: float | None = None
    options: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "required": self.required,
            "category": self.category,
            "unit": self.unit,
            "scale_note": self.scale_note,
            "min_plausible": self.min_plausible,
            "max_plausible": self.max_plausible,
            "typical_min": self.typical_min,
            "typical_max": self.typical_max,
            "step": self.step,
            "options": list(self.options),
        }


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "N": FeatureSpec(
        name="N",
        label="Available Nitrogen (N)",
        required=True,
        category="core_nutrient",
        unit="kg/ha",
        scale_note=(
            "Available soil nitrogen (alkaline KMnO4 / lab equivalent) in kg/ha. "
            "Typical agricultural range: 20–240 kg/ha (Low <280, Medium 280–560 in total-N scales; "
            "many crop-recommendation datasets use available extractable N in 0–160 kg/ha)."
        ),
        min_plausible=0.0,
        max_plausible=450.0,
        typical_min=10.0,
        typical_max=180.0,
        step=1.0,
    ),
    "P": FeatureSpec(
        name="P",
        label="Available Phosphorus (P)",
        required=True,
        category="core_nutrient",
        unit="kg/ha",
        scale_note=(
            "Available phosphorus (Olsen / Bray P) in kg/ha. "
            "Note: P2O5 lab values convert to elemental P via P = P2O5 × 0.436."
        ),
        min_plausible=0.0,
        max_plausible=250.0,
        typical_min=5.0,
        typical_max=145.0,
        step=1.0,
    ),
    "K": FeatureSpec(
        name="K",
        label="Available Potassium (K)",
        required=True,
        category="core_nutrient",
        unit="kg/ha",
        scale_note=(
            "Exchangeable potassium (ammonium acetate extractable) in kg/ha. "
            "Note: K2O values convert to elemental K via K = K2O × 0.830."
        ),
        min_plausible=0.0,
        max_plausible=500.0,
        typical_min=10.0,
        typical_max=250.0,
        step=1.0,
    ),
    "pH": FeatureSpec(
        name="pH",
        label="Soil pH",
        required=True,
        category="core_nutrient",
        unit="pH units (1:2.5 H2O)",
        scale_note=(
            "Logarithmic acidity/alkalinity scale (0–14). Strongly acidic <5.5, "
            "neutral 6.5–7.5, alkaline >8.0."
        ),
        min_plausible=2.5,
        max_plausible=10.5,
        typical_min=4.5,
        typical_max=8.8,
        step=0.1,
    ),
    "soil_type": FeatureSpec(
        name="soil_type",
        label="Soil Type",
        required=False,
        category="soil_context",
        unit="classification",
        scale_note=(
            "Pedological / agronomic soil group (e.g., Red Soil, Black Soil / Black Cotton Soil, "
            "Alluvial Soil, Laterite Soil, Sandy Loam, Clay Loam). Optional, but strongly affects water retention and nutrient availability."
        ),
        options=tuple(SOIL_TYPES),
    ),
    "region": FeatureSpec(
        name="region",
        label="Geographical Region / Agro-Climatic Zone",
        required=False,
        category="location_context",
        unit="region",
        scale_note=(
            "Agro-climatic region or state/district mapping. Optional, used to contextualize "
            "regional crop suitability and surface generalization warnings."
        ),
        options=tuple(REGIONS),
    ),
    "EC": FeatureSpec(
        name="EC",
        label="Electrical Conductivity (EC)",
        required=False,
        category="optional_soil",
        unit="dS/m",
        scale_note="Soluble salt concentration (1:2 soil-water extract). Normal <1.0 dS/m; saline >2.0 dS/m.",
        min_plausible=0.0,
        max_plausible=16.0,
        typical_min=0.05,
        typical_max=2.5,
        step=0.05,
    ),
    "OC": FeatureSpec(
        name="OC",
        label="Organic Carbon (OC)",
        required=False,
        category="optional_soil",
        unit="%",
        scale_note="Walkley-Black organic carbon percentage. Low <0.5%, Medium 0.5–0.75%, High >0.75%.",
        min_plausible=0.0,
        max_plausible=10.0,
        typical_min=0.15,
        typical_max=2.5,
        step=0.05,
    ),
    "moisture": FeatureSpec(
        name="moisture",
        label="Soil Moisture",
        required=False,
        category="optional_soil",
        unit="% VWC",
        scale_note=(
            "Volumetric Water Content (% VWC) is the model's native moisture scale. Also supports "
            "% Gravimetric or kPa (Tension) with explicit unit preservation (no silent unit conflation). "
            "Note: moisture is transient and varies with depth, timing, irrigation, and rainfall."
        ),
        min_plausible=0.0,
        max_plausible=100.0,
        typical_min=10.0,
        typical_max=75.0,
        step=1.0,
        options=tuple(MOISTURE_UNITS),
    ),
    "soil_texture": FeatureSpec(
        name="soil_texture",
        label="Soil Texture",
        required=False,
        category="soil_context",
        unit="USDA class",
        scale_note="Textural class (Loamy, Clayey, Sandy, Silty, Sandy Loam, Clay Loam).",
        options=tuple(SOIL_TEXTURES),
    ),
    "temperature": FeatureSpec(
        name="temperature",
        label="Mean Temperature",
        required=False,
        category="optional_climate",
        unit="°C",
        scale_note="Growing-season ambient temperature in degrees Celsius.",
        min_plausible=-5.0,
        max_plausible=55.0,
        typical_min=10.0,
        typical_max=40.0,
        step=0.5,
    ),
    "rainfall": FeatureSpec(
        name="rainfall",
        label="Seasonal / Annual Rainfall",
        required=False,
        category="optional_climate",
        unit="mm",
        scale_note="Expected seasonal or annual precipitation in millimeters.",
        min_plausible=0.0,
        max_plausible=5000.0,
        typical_min=200.0,
        typical_max=2500.0,
        step=10.0,
    ),
    "season": FeatureSpec(
        name="season",
        label="Cropping Season",
        required=False,
        category="location_context",
        unit="season",
        scale_note="Target agricultural season (Kharif, Rabi, Zaid, or Perennial).",
        options=tuple(SEASONS),
    ),
    "climate_zone": FeatureSpec(
        name="climate_zone",
        label="Climate Zone",
        required=False,
        category="location_context",
        unit="zone",
        scale_note="Macro-climatic moisture/thermal regime (Arid, Semi-Arid, Sub-Humid, Humid Tropical, Temperate).",
        options=tuple(CLIMATE_ZONES),
    ),
}

AGRONOMIC_DISCLAIMER = (
    "Decision-Support Notice: Crop recommendations are statistical estimates derived from "
    "historical soil-nutrient, soil-type, and regional patterns in the active training dataset. "
    "They do NOT guarantee yield or profitability and must not replace site-specific agronomic advice. "
    "Before planting, verify local micro-climate, irrigation availability, seasonal timing, pest/disease "
    "pressure, seed variety suitability, market conditions, and consult a certified local agronomist or "
    "agricultural extension officer."
)


def normalize_soil_type(value: str | None) -> tuple[str, str | None]:
    """Normalize raw soil type text to canonical soil group; return (canonical, custom_note)."""
    if value is None or not str(value).strip():
        return "Unknown", None
    raw = str(value).strip()
    lowered = raw.lower().replace("_", " ").replace("-", " ")
    lowered = " ".join(lowered.split())
    if lowered in ("unknown", "none", "na", "n/a", ""):
        return "Unknown", None
    if raw in SOIL_TYPES:
        return raw, None
    if lowered in SOIL_TYPE_ALIASES:
        return SOIL_TYPE_ALIASES[lowered], None
    for key, canonical in SOIL_TYPE_ALIASES.items():
        if key in lowered:
            return canonical, None
    return "Other / Custom", raw


def normalize_region(location_text: str | None, explicit_region: str | None = None) -> tuple[str, str | None]:
    """Resolve explicit region or location text to canonical agro-climatic region."""
    if explicit_region and explicit_region.strip():
        candidate = explicit_region.strip()
        if candidate in REGIONS:
            return candidate, location_text.strip() if location_text else None
        lowered_exp = candidate.lower()
        for kw, reg in sorted(LOCATION_KEYWORD_TO_REGION.items(), key=lambda kv: (kv[0] in {"maharashtra", "karnataka", "andhra pradesh", "west bengal", "madhya pradesh", "gujarat"}, -len(kv[0]))):
            if kw in lowered_exp:
                return reg, location_text.strip() if location_text else candidate
        if lowered_exp not in ("unknown", "none", "na", "n/a"):
            return "Other / Custom", candidate

    if location_text and location_text.strip():
        loc = location_text.strip()
        lowered = loc.lower()
        if lowered in ("unknown", "none", "na", "n/a"):
            return "Unknown", None
        if loc in REGIONS:
            return loc, loc
        for kw, reg in sorted(LOCATION_KEYWORD_TO_REGION.items(), key=lambda kv: (kv[0] in {"maharashtra", "karnataka", "andhra pradesh", "west bengal", "madhya pradesh", "gujarat"}, -len(kv[0]))):
            if kw in lowered:
                return reg, loc
        return "Other / Custom", loc

    return "Unknown", None
