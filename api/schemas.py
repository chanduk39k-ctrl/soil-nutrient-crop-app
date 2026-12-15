"""Pydantic schemas for request validation and typed API responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    N: float = Field(..., description="Available Nitrogen in kg/ha")
    P: float = Field(..., description="Available Phosphorus in kg/ha")
    K: float = Field(..., description="Available Potassium in kg/ha")
    pH: float = Field(..., description="Soil pH (0–14 scale)")

    soil_type: str | None = Field(default="Unknown", description="Pedological soil type")
    region: str | None = Field(default="Unknown", description="Geographical region / agro-climatic zone")
    location_text: str | None = Field(default=None, description="District, state, or farm location text")
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)

    soil_texture: str | None = Field(default="Unknown")
    season: str | None = Field(default="Unknown")
    climate_zone: str | None = Field(default="Unknown")

    EC: float | None = Field(default=None, description="Electrical Conductivity in dS/m")
    OC: float | None = Field(default=None, description="Organic Carbon in %")
    moisture: float | None = Field(default=None, description="Soil Moisture reading")
    moisture_unit: Literal["% VWC", "% Gravimetric", "kPa (Tension)"] = Field(
        default="% VWC",
        description="Explicit unit of the soil moisture reading",
    )
    temperature: float | None = Field(default=None, description="Mean temperature in °C")
    rainfall: float | None = Field(default=None, description="Seasonal/annual rainfall in mm")

    model_key: str | None = Field(
        default=None,
        description="Optional classifier key; defaults to best validation-selected model",
    )

    @field_validator("soil_type", "region", "soil_texture", "season", "climate_zone", mode="before")
    @classmethod
    def _empty_to_unknown(cls, value: str | None) -> str:
        if value is None or not str(value).strip():
            return "Unknown"
        return str(value).strip()


class TrainRequest(BaseModel):
    dataset_name: str | None = Field(
        default=None,
        description="Optional dataset filename inside data/ or data/uploads/; defaults to reference dataset.",
    )
    random_state: int = Field(default=42, ge=0, le=100000)
