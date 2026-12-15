"""Unit tests for agronomic input validation, soil type / region normalization, and moisture unit guardrails."""

import pytest

from ml.config import normalize_region, normalize_soil_type
from ml.predictor import validate_soil_inputs


def test_validate_valid_core_only():
    validate_soil_inputs({"N": 90, "P": 45, "K": 50, "pH": 6.5})


def test_validate_rejects_missing_core_fields():
    with pytest.raises(ValueError, match="Required parameter 'P' is missing"):
        validate_soil_inputs({"N": 90, "K": 50, "pH": 6.5})


def test_validate_rejects_implausible_ph():
    with pytest.raises(ValueError, match="physically plausible maximum"):
        validate_soil_inputs({"N": 90, "P": 45, "K": 50, "pH": 13.5})


def test_validate_moisture_unit_bounds():
    validate_soil_inputs({"N": 80, "P": 40, "K": 40, "pH": 6.5, "moisture": 35, "moisture_unit": "% VWC"})
    validate_soil_inputs({"N": 80, "P": 40, "K": 40, "pH": 6.5, "moisture": 250, "moisture_unit": "kPa (Tension)"})
    with pytest.raises(ValueError, match="Soil Moisture"):
        validate_soil_inputs({"N": 80, "P": 40, "K": 40, "pH": 6.5, "moisture": 120, "moisture_unit": "% VWC"})


def test_soil_type_normalization():
    assert normalize_soil_type("Black Cotton Soil") == ("Black Soil / Black Cotton Soil", None)
    assert normalize_soil_type("Vertisol") == ("Black Soil / Black Cotton Soil", None)
    assert normalize_soil_type("Red Loamy") == ("Red Soil", None)
    assert normalize_soil_type("Lateritic") == ("Laterite Soil", None)
    assert normalize_soil_type("Volcanic Loam") == ("Other / Custom", "Volcanic Loam")
    assert normalize_soil_type("") == ("Unknown", None)


def test_region_normalization():
    assert normalize_region("Nagpur, Maharashtra") == ("Deccan Plateau", "Nagpur, Maharashtra")
    assert normalize_region("Ludhiana, Punjab") == ("Indo-Gangetic Plain", "Ludhiana, Punjab")
    assert normalize_region("Western Ghats") == ("Western Ghats & Konkan", "Western Ghats")
    assert normalize_region("Napa Valley, California") == ("Other / Custom", "Napa Valley, California")
    assert normalize_region(None) == ("Unknown", None)
