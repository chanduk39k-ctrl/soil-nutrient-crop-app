"""Domain parser for extracting NPK, pH, moisture, soil type, location, and optional lab metrics."""

from __future__ import annotations

import re
from typing import Any

from ml.config import (
    LOCATION_KEYWORD_TO_REGION,
    SOIL_TYPE_ALIASES,
    normalize_region,
    normalize_soil_type,
)
from ocr_parser.engine import ExtractionOutcome, extract_text_from_document


def _clean_text_lines(raw_text: str) -> list[str]:
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def _extract_numeric_match(
    lines: list[str],
    patterns: list[re.Pattern[str]],
    default_unit: str,
    field_name: str,
) -> dict[str, Any]:
    for line in lines:
        for idx, pat in enumerate(patterns):
            match = pat.search(line)
            if not match:
                continue
            raw_num = match.group("val").replace(",", "")
            try:
                val = float(raw_num)
            except ValueError:
                continue

            raw_unit = (match.groupdict().get("unit") or "").strip()
            confidence = "high" if idx == 0 else "medium"
            return _normalize_extracted_unit(
                field_name=field_name,
                val=val,
                raw_unit=raw_unit,
                default_unit=default_unit,
                confidence=confidence,
                snippet=line,
            )

    return {
        "value": None,
        "unit": default_unit,
        "original_value": None,
        "original_unit": None,
        "converted": False,
        "conversion_note": None,
        "confidence": "missing",
        "snippet": None,
    }


def _normalize_extracted_unit(
    field_name: str,
    val: float,
    raw_unit: str,
    default_unit: str,
    confidence: str,
    snippet: str,
) -> dict[str, Any]:
    u_low = raw_unit.lower().replace(" ", "")
    converted = False
    note: str | None = None
    norm_val = val
    norm_unit = default_unit

    if field_name in {"N", "P", "K"}:
        if "ppm" in u_low or "mg/kg" in u_low:
            norm_val = round(val * 2.24, 2)
            converted = True
            note = f"Converted {val} {raw_unit} to {norm_val} kg/ha (×2.24 15cm furrow-slice factor)."
        elif field_name == "P" and ("p2o5" in snippet.lower() or "p₂o₅" in snippet.lower()):
            norm_val = round(val * 0.436, 2)
            converted = True
            note = f"Converted {val} P2O5 to {norm_val} elemental P kg/ha (×0.436)."
        elif field_name == "K" and ("k2o" in snippet.lower() or "k₂o" in snippet.lower()):
            norm_val = round(val * 0.830, 2)
            converted = True
            note = f"Converted {val} K2O to {norm_val} elemental K kg/ha (×0.830)."
        elif "lb/ac" in u_low or "lbs/ac" in u_low:
            norm_val = round(val * 1.121, 2)
            converted = True
            note = f"Converted {val} lb/acre to {norm_val} kg/ha (×1.121)."
        elif not raw_unit:
            confidence = "medium"
            note = f"Unit not explicit in snippet; assumed {default_unit} — please verify in review."

    elif field_name == "EC":
        if "µs" in u_low or "us/cm" in u_low:
            norm_val = round(val / 1000.0, 3)
            converted = True
            note = f"Converted {val} µS/cm to {norm_val} dS/m (÷1000)."
        elif "ms/cm" in u_low:
            norm_val = round(val, 3)
            note = "mS/cm is numerically equivalent to dS/m."

    elif field_name == "moisture":
        snip_low = snippet.lower()
        if "kpa" in u_low or "cbar" in u_low or "tension" in snip_low:
            norm_unit = "kPa (Tension)"
            note = "Detected soil water tension (kPa); kept explicit without converting to % VWC."
        elif "grav" in snip_low or "mass" in snip_low or "w/w" in u_low:
            norm_unit = "% Gravimetric"
            note = "Detected gravimetric moisture (%); kept explicit without silent VWC conflation."
        else:
            norm_unit = "% VWC"
            if not raw_unit and "vwc" not in snip_low:
                confidence = "medium"
                note = "Assumed % VWC; change unit selector if report used % Gravimetric or kPa."

    elif field_name == "temperature":
        if "f" in u_low and "c" not in u_low:
            norm_val = round((val - 32.0) * 5.0 / 9.0, 2)
            converted = True
            note = f"Converted {val} °F to {norm_val} °C."

    elif field_name == "rainfall":
        if u_low == "cm":
            norm_val = round(val * 10.0, 1)
            converted = True
            note = f"Converted {val} cm to {norm_val} mm."

    return {
        "value": round(norm_val, 3),
        "unit": norm_unit,
        "original_value": val,
        "original_unit": raw_unit or None,
        "converted": converted,
        "conversion_note": note,
        "confidence": confidence,
        "snippet": snippet,
    }


def _extract_soil_type(lines: list[str]) -> dict[str, Any]:
    label_pat = re.compile(
        r"(?:soil\s*(?:type|group|class|order)|type\s*of\s*soil)\s*[:\-–=]\s*(?P<val>.+)$",
        re.IGNORECASE,
    )
    for line in lines:
        m = label_pat.search(line)
        if m:
            raw = m.group("val").strip(" .;|")
            canonical, custom = normalize_soil_type(raw)
            return {
                "value": canonical,
                "raw_value": raw,
                "custom_note": custom,
                "confidence": "high" if canonical != "Other / Custom" else "medium",
                "snippet": line,
            }

    # Fallback: scan lines for known soil-type keywords
    sorted_keys = sorted(SOIL_TYPE_ALIASES.keys(), key=len, reverse=True)
    for line in lines:
        low = line.lower()
        for key in sorted_keys:
            if key in {"other", "custom", "red", "black", "clay", "sandy"}:
                continue
            if re.search(rf"\b{re.escape(key)}\b", low):
                canonical = SOIL_TYPE_ALIASES[key]
                return {
                    "value": canonical,
                    "raw_value": key,
                    "custom_note": None,
                    "confidence": "medium",
                    "snippet": line,
                }

    return {
        "value": None,
        "raw_value": None,
        "custom_note": None,
        "confidence": "missing",
        "snippet": None,
    }


def _extract_soil_texture(lines: list[str]) -> dict[str, Any]:
    pat = re.compile(
        r"(?:soil\s*texture|texture\s*class|texture)\s*[:\-–=]\s*(?P<val>[A-Za-z\s\-]+)",
        re.IGNORECASE,
    )
    texture_options = [
        "Sandy Loam",
        "Clay Loam",
        "Silty Loam",
        "Loamy",
        "Clayey",
        "Sandy",
        "Silty",
    ]
    for line in lines:
        m = pat.search(line)
        if m:
            raw = m.group("val").strip()
            low = raw.lower()
            for opt in texture_options:
                if opt.lower() in low or opt.lower().rstrip("y") in low:
                    return {"value": opt, "confidence": "high", "snippet": line}
            return {"value": raw, "confidence": "medium", "snippet": line}

    return {"value": None, "confidence": "missing", "snippet": None}


def _extract_location(lines: list[str]) -> dict[str, Any]:
    loc_pat = re.compile(
        r"(?:location|geographical\s*location|region|agro[\-\s]*climatic\s*zone|"
        r"district|state|village\s*/?\s*district|farm\s*location|address)\s*[:\-–=]\s*(?P<val>.+)$",
        re.IGNORECASE,
    )
    collected_parts: list[str] = []
    snippets: list[str] = []
    for line in lines:
        m = loc_pat.search(line)
        if m:
            part = m.group("val").strip(" .;|")
            if part:
                collected_parts.append(part)
                snippets.append(line)

    if collected_parts:
        combined_loc = ", ".join(dict.fromkeys(collected_parts))
        region, resolved_note = normalize_region(combined_loc)
        return {
            "location_text": combined_loc,
            "region": region,
            "resolved_note": resolved_note,
            "confidence": "high" if region not in ("Unknown", "Other / Custom") else "medium",
            "snippet": " | ".join(snippets),
        }

    # Keyword scan fallback across lines
    for line in lines:
        low = line.lower()
        for kw, reg in LOCATION_KEYWORD_TO_REGION.items():
            if re.search(rf"\b{re.escape(kw)}\b", low):
                return {
                    "location_text": line.strip(),
                    "region": reg,
                    "resolved_note": kw.title(),
                    "confidence": "medium",
                    "snippet": line,
                }

    return {
        "location_text": None,
        "region": None,
        "resolved_note": None,
        "confidence": "missing",
        "snippet": None,
    }


def _extract_season(lines: list[str]) -> dict[str, Any]:
    pat = re.compile(r"(?:season|cropping\s*season)\s*[:\-–=]\s*(?P<val>.+)$", re.IGNORECASE)
    for line in lines:
        m = pat.search(line)
        txt = m.group("val").lower() if m else line.lower()
        if "kharif" in txt:
            return {"value": "Kharif (Monsoon)", "confidence": "high" if m else "medium", "snippet": line}
        if "rabi" in txt:
            return {"value": "Rabi (Winter)", "confidence": "high" if m else "medium", "snippet": line}
        if "zaid" in txt or "summer" in txt:
            return {"value": "Zaid (Summer)", "confidence": "high" if m else "medium", "snippet": line}
        if "perennial" in txt:
            return {"value": "Perennial / Year-Round", "confidence": "high" if m else "medium", "snippet": line}
    return {"value": None, "confidence": "missing", "snippet": None}


def parse_soil_report_text(raw_text: str) -> dict[str, Any]:
    """Parse structured soil parameters, soil type, moisture, and location from report text."""
    lines = _clean_text_lines(raw_text)

    num = r"(?P<val>\d+(?:[.,]\d+)?)"
    unit_npk = r"(?P<unit>kg\s*/\s*ha|kg\s*ha\^-?1|ppm|mg\s*/\s*kg|lbs?\s*/\s*ac(?:re)?|%)?"

    n_res = _extract_numeric_match(
        lines,
        [
            re.compile(rf"(?:available\s+)?nitrogen(?:\s*\(\s*N\s*\))?\s*[:\-–=]?\s*{num}\s*{unit_npk}", re.IGNORECASE),
            re.compile(rf"\bN\b\s*[:\-–=]\s*{num}\s*{unit_npk}", re.IGNORECASE),
        ],
        "kg/ha",
        "N",
    )
    p_res = _extract_numeric_match(
        lines,
        [
            re.compile(rf"(?:available\s+)?phosphor(?:us|ous)(?:\s*\(\s*P(?:2O5)?\s*\))?\s*[:\-–=]?\s*{num}\s*{unit_npk}", re.IGNORECASE),
            re.compile(rf"\bP(?:2O5)?\b\s*[:\-–=]\s*{num}\s*{unit_npk}", re.IGNORECASE),
        ],
        "kg/ha",
        "P",
    )
    k_res = _extract_numeric_match(
        lines,
        [
            re.compile(rf"(?:available\s+|exchangeable\s+)?potassium(?:\s*\(\s*K(?:2O)?\s*\))?\s*[:\-–=]?\s*{num}\s*{unit_npk}", re.IGNORECASE),
            re.compile(rf"\bK(?:2O)?\b\s*[:\-–=]\s*{num}\s*{unit_npk}", re.IGNORECASE),
        ],
        "kg/ha",
        "K",
    )
    ph_res = _extract_numeric_match(
        lines,
        [
            re.compile(rf"(?:soil\s+)?pH(?:\s*\([^)]+\))?\s*[:\-–=]?\s*{num}", re.IGNORECASE),
            re.compile(rf"soil\s+reaction\s*[:\-–=]?\s*{num}", re.IGNORECASE),
        ],
        "pH",
        "pH",
    )
    ec_res = _extract_numeric_match(
        lines,
        [
            re.compile(rf"(?:electrical\s+conductivity|E\.?C\.?)(?:\s*\([^)]+\))?\s*[:\-–=]?\s*{num}\s*(?P<unit>dS\s*/\s*m|mS\s*/\s*cm|[µu]S\s*/\s*cm)?", re.IGNORECASE),
        ],
        "dS/m",
        "EC",
    )
    oc_res = _extract_numeric_match(
        lines,
        [
            re.compile(rf"(?:organic\s+carbon|O\.?C\.?)(?:\s*\([^)]+\))?\s*[:\-–=]?\s*{num}\s*(?P<unit>%)?", re.IGNORECASE),
        ],
        "%",
        "OC",
    )
    moisture_res = _extract_numeric_match(
        lines,
        [
            re.compile(
                rf"(?:soil\s+)?(?:moisture(?:\s+content)?|volumetric\s+water\s+content|VWC|soil\s+water\s+tension)\s*"
                rf"(?:\([^)]+\))?\s*[:\-–=]?\s*{num}\s*(?P<unit>(?:%|0/0)\s*VWC|(?:%|0/0)\s*grav(?:imetric)?|%|0/0|kPa|cbar)?",
                re.IGNORECASE,
            ),
        ],
        "% VWC",
        "moisture",
    )
    temp_res = _extract_numeric_match(
        lines,
        [
            re.compile(rf"(?:mean\s+|ambient\s+)?temp(?:erature)?(?:\s*\([^)]+\))?\s*[:\-–=]?\s*{num}\s*(?P<unit>°?\s*[CF])?", re.IGNORECASE),
        ],
        "°C",
        "temperature",
    )
    rain_res = _extract_numeric_match(
        lines,
        [
            re.compile(rf"(?:(?:annual\s+|seasonal\s+)?(?:rainfall|precipitation))(?:\s*\([^)]+\))?\s*[:\-–=]?\s*{num}\s*(?P<unit>mm|cm)?", re.IGNORECASE),
        ],
        "mm",
        "rainfall",
    )

    soil_type_res = _extract_soil_type(lines)
    soil_texture_res = _extract_soil_texture(lines)
    location_res = _extract_location(lines)
    season_res = _extract_season(lines)

    fields = {
        "N": n_res,
        "P": p_res,
        "K": k_res,
        "pH": ph_res,
        "EC": ec_res,
        "OC": oc_res,
        "moisture": moisture_res,
        "temperature": temp_res,
        "rainfall": rain_res,
        "soil_type": soil_type_res,
        "soil_texture": soil_texture_res,
        "location": location_res,
        "season": season_res,
    }

    missing_core = [k for k in ("N", "P", "K", "pH") if fields[k]["value"] is None]
    parse_warnings: list[str] = []
    if missing_core:
        parse_warnings.append(
            f"Could not automatically extract required fields: {', '.join(missing_core)}. "
            "Please enter or verify them in the Extracted Values Review & Edit step."
        )
    if soil_type_res["value"] is None:
        parse_warnings.append(
            "Soil Type was not detected in the report; you can select it manually or leave it optional."
        )
    if location_res["region"] is None:
        parse_warnings.append(
            "Geographical location / region was not detected; you can enter district/state or leave it optional."
        )

    return {
        "fields": fields,
        "suggested_payload": {
            "N": n_res["value"],
            "P": p_res["value"],
            "K": k_res["value"],
            "pH": ph_res["value"],
            "EC": ec_res["value"],
            "OC": oc_res["value"],
            "moisture": moisture_res["value"],
            "moisture_unit": moisture_res["unit"],
            "temperature": temp_res["value"],
            "rainfall": rain_res["value"],
            "soil_type": soil_type_res["value"] or "Unknown",
            "soil_texture": soil_texture_res["value"] or "Unknown",
            "region": location_res["region"] or "Unknown",
            "location_text": location_res["location_text"] or "",
            "season": season_res["value"] or "Unknown",
        },
        "missing_core_fields": missing_core,
        "parse_warnings": parse_warnings,
    }


def extract_and_parse_report(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Full end-to-end report extraction + structured domain parsing for JPG, PNG, PDF."""
    outcome: ExtractionOutcome = extract_text_from_document(file_bytes, filename)
    parsed = parse_soil_report_text(outcome.raw_text)
    all_warnings = list(dict.fromkeys([*outcome.warnings, *parsed["parse_warnings"]]))
    return {
        "filename": filename,
        "extraction": outcome.to_dict(),
        "parsed": parsed,
        "warnings": all_warnings,
    }
