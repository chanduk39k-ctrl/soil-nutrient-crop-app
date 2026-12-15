import React, { useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Droplets,
  FileText,
  FileUp,
  Info,
  Layers,
  Loader2,
  MapPin,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";

const CONFIDENCE_STYLES = {
  high: "bg-emerald-50 text-emerald-800 border-emerald-200",
  medium: "bg-amber-50 text-amber-800 border-amber-200",
  missing: "bg-slate-100 text-slate-600 border-slate-200",
};

const SOIL_SWATCHES = {
  "Red Soil": "bg-terracotta-600",
  "Black Soil / Black Cotton Soil": "bg-stone-800",
  "Alluvial Soil": "bg-amber-700",
  "Laterite Soil": "bg-orange-700",
  "Sandy Loam": "bg-amber-300",
  "Clay Loam": "bg-stone-500",
  "Other / Custom": "bg-canopy-700",
  Unknown: "bg-slate-300",
};

function NutrientSliderField({ spec, value, onChange }) {
  const numVal = value === "" || value === null || value === undefined ? "" : Number(value);
  const hasVal = numVal !== "" && !Number.isNaN(numVal);
  const outOfTypical =
    hasVal &&
    spec.typical_min !== null &&
    spec.typical_max !== null &&
    (numVal < spec.typical_min || numVal > spec.typical_max);
  const outOfPlausible =
    hasVal &&
    spec.min_plausible !== null &&
    spec.max_plausible !== null &&
    (numVal < spec.min_plausible || numVal > spec.max_plausible);

  return (
    <div className="rounded-xl border border-loam-200 bg-white p-4 shadow-sm transition hover:border-canopy-700/40">
      <div className="flex items-start justify-between gap-2">
        <div>
          <label className="text-sm font-semibold text-slate-900">{spec.label}</label>
          <p className="mt-0.5 text-xs text-slate-500">{spec.scale_note}</p>
        </div>
        <span className="shrink-0 rounded-md bg-loam-100 px-2 py-0.5 font-mono text-xs font-medium text-loam-800">
          {spec.unit}
        </span>
      </div>

      <div className="mt-3 flex items-center gap-3">
        <input
          type="range"
          min={spec.min_plausible ?? 0}
          max={spec.max_plausible ?? 300}
          step={spec.step ?? 1}
          value={hasVal ? Math.min(Math.max(numVal, spec.min_plausible), spec.max_plausible) : spec.typical_min}
          onChange={(e) => onChange(e.target.value)}
          className="h-2 w-full cursor-pointer rounded-lg bg-loam-200"
        />
        <input
          type="number"
          step={spec.step ?? "any"}
          value={value ?? ""}
          onChange={(e) => onChange(e.target.value)}
          placeholder="Value"
          className={`w-24 rounded-lg border px-2.5 py-1.5 text-right font-mono text-sm font-semibold outline-none focus:ring-2 ${
            outOfPlausible
              ? "border-red-400 bg-red-50 text-red-900 focus:ring-red-200"
              : outOfTypical
              ? "border-amber-400 bg-amber-50 text-amber-900 focus:ring-amber-200"
              : "border-loam-200 bg-loam-50 text-slate-900 focus:border-canopy-700 focus:ring-canopy-100"
          }`}
        />
      </div>

      <div className="mt-2 flex items-center justify-between text-[11px] font-mono text-slate-500">
        <span>
          Typical: {spec.typical_min}–{spec.typical_max} {spec.unit}
        </span>
        <span>
          Plausible: {spec.min_plausible}–{spec.max_plausible}
        </span>
      </div>

      {outOfPlausible ? (
        <p className="mt-2 flex items-center gap-1.5 text-xs font-medium text-red-700">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
          Outside physically plausible bounds ({spec.min_plausible}–{spec.max_plausible}).
        </p>
      ) : outOfTypical ? (
        <p className="mt-2 flex items-center gap-1.5 text-xs font-medium text-amber-700">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
          Outside typical agricultural range — prediction will flag extrapolation.
        </p>
      ) : null}
    </div>
  );
}

export default function SoilInputStudio({
  schema,
  formData,
  setFormData,
  extractionResult,
  onExtractFile,
  onExtractSample,
  extracting,
  onPredict,
  predicting,
  evaluation,
}) {
  const fileInputRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const [showRawText, setShowRawText] = useState(false);
  const [reviewApproved, setReviewApproved] = useState(false);

  const features = schema?.features || {};
  const moistureUnitSpecs = schema?.moisture_unit_specs || {};
  const currentMoistureSpec = moistureUnitSpecs[formData.moisture_unit] || moistureUnitSpecs["% VWC"] || {};

  const updateField = (name, val) => {
    setFormData((prev) => ({ ...prev, [name]: val }));
  };

  const handleFiles = async (files) => {
    if (!files || !files.length) return;
    setReviewApproved(false);
    await onExtractFile(files[0]);
  };

  const handleSampleClick = async (sampleName) => {
    setReviewApproved(false);
    await onExtractSample(sampleName);
  };

  const extractedFields = extractionResult?.parsed?.fields || {};
  const coreFieldKeys = ["N", "P", "K", "pH"];

  const numericMoisture =
    formData.moisture === "" || formData.moisture === null || formData.moisture === undefined
      ? null
      : Number(formData.moisture);
  const moistureOutOfTypical =
    numericMoisture !== null &&
    !Number.isNaN(numericMoisture) &&
    currentMoistureSpec.typical_min !== undefined &&
    (numericMoisture < currentMoistureSpec.typical_min || numericMoisture > currentMoistureSpec.typical_max);

  return (
    <div className="space-y-6">
      {/* Top Banner: Soil Test Report Upload (JPG, PNG, PDF) */}
      <section className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-4 md:flex-row md:items-start md:justify-between">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full bg-canopy-50 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-canopy-800">
              <FileUp className="h-3.5 w-3.5" />
              Step 1 · Optional Lab Report Ingestion
            </div>
            <h2 className="mt-2 font-serif text-2xl text-slate-900">
              Upload Soil Test Report (JPG, PNG, PDF)
            </h2>
            <p className="mt-1 max-w-2xl text-sm text-slate-600">
              Upload a digital PDF, scanned lab card, or photograph. Extracted N, P, K, pH, Soil Moisture,
              Soil Type, and Geographical Location always pass through an interactive review step before inference.
            </p>
          </div>

          {schema?.sample_reports?.length > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-slate-500">Try sample report:</span>
              {schema.sample_reports.map((sample) => (
                <button
                  key={sample.name}
                  type="button"
                  disabled={extracting}
                  onClick={() => handleSampleClick(sample.name)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-loam-200 bg-loam-50 px-3 py-1.5 text-xs font-semibold text-canopy-900 transition hover:border-canopy-700 hover:bg-canopy-50 disabled:opacity-50"
                >
                  <FileText className="h-3.5 w-3.5" />
                  {sample.name}
                </button>
              ))}
            </div>
          )}
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            handleFiles(e.dataTransfer.files);
          }}
          onClick={() => fileInputRef.current?.click()}
          className={`mt-5 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-7 text-center transition ${
            dragActive
              ? "border-canopy-700 bg-canopy-50"
              : "border-loam-300 bg-loam-50/60 hover:border-canopy-700/60 hover:bg-loam-50"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,.pdf"
            className="hidden"
            onChange={(e) => handleFiles(e.target.files)}
          />
          {extracting ? (
            <div className="flex items-center gap-3 text-canopy-800">
              <Loader2 className="h-5 w-5 animate-spin" />
              <span className="text-sm font-medium">Running OCR & PDF layout extraction...</span>
            </div>
          ) : (
            <>
              <div className="flex h-11 w-11 items-center justify-center rounded-full bg-canopy-900 text-white shadow-sm">
                <FileUp className="h-5 w-5" />
              </div>
              <p className="mt-3 text-sm font-semibold text-slate-800">
                Drop a JPG, PNG, or PDF soil report here, or click to browse
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Supports digital PDFs, multi-page scanned PDFs, and mobile lab report photos
              </p>
            </>
          )}
        </div>

        {/* Interactive Extracted Values Review & Edit Step */}
        {extractionResult && (
          <div className="mt-6 rounded-xl border border-canopy-700/30 bg-canopy-50/40 p-5">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-canopy-700" />
                  <h3 className="text-sm font-bold uppercase tracking-wide text-canopy-900">
                    Extracted Values Review & Edit — {extractionResult.filename}
                  </h3>
                </div>
                <p className="mt-0.5 font-mono text-xs text-slate-600">
                  Method: {extractionResult.extraction?.extraction_method} · Pages:{" "}
                  {extractionResult.extraction?.pages_processed}
                  {extractionResult.extraction?.ocr_engine
                    ? ` · OCR: ${extractionResult.extraction.ocr_engine}`
                    : ""}
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowRawText((s) => !s)}
                  className="rounded-lg border border-loam-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-loam-50"
                >
                  {showRawText ? "Hide Raw Extracted Text" : "Inspect Raw Extracted Text"}
                </button>
                <button
                  type="button"
                  onClick={() => setReviewApproved(true)}
                  className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    reviewApproved
                      ? "bg-emerald-700 text-white"
                      : "bg-canopy-900 text-white hover:bg-canopy-800"
                  }`}
                >
                  {reviewApproved ? "Values Verified" : "Mark Reviewed"}
                </button>
              </div>
            </div>

            {extractionResult.warnings?.length > 0 && (
              <div className="mt-3 space-y-1.5">
                {extractionResult.warnings.map((w, idx) => (
                  <div
                    key={idx}
                    className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900"
                  >
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            )}

            <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {["N", "P", "K", "pH", "moisture", "EC", "OC"].map((key) => {
                const info = extractedFields[key];
                if (!info) return null;
                return (
                  <div key={key} className="rounded-lg border border-loam-200 bg-white p-3">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-bold text-slate-800">{key}</span>
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                          CONFIDENCE_STYLES[info.confidence] || CONFIDENCE_STYLES.missing
                        }`}
                      >
                        {info.confidence}
                      </span>
                    </div>
                    <div className="mt-1.5 font-mono text-sm font-semibold text-slate-900">
                      {info.value !== null && info.value !== undefined
                        ? `${info.value} ${info.unit || ""}`
                        : "Not detected"}
                    </div>
                    {info.conversion_note && (
                      <p className="mt-1 text-[11px] text-canopy-800">{info.conversion_note}</p>
                    )}
                    {info.snippet && (
                      <p className="mt-1 truncate font-mono text-[10px] text-slate-400" title={info.snippet}>
                        “{info.snippet}”
                      </p>
                    )}
                  </div>
                );
              })}

              {/* Extracted Soil Type + Location preview cards */}
              <div className="rounded-lg border border-loam-200 bg-white p-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-bold text-slate-800">Soil Type & Location</span>
                  <span
                    className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                      CONFIDENCE_STYLES[
                        extractedFields.soil_type?.confidence !== "missing"
                          ? extractedFields.soil_type?.confidence
                          : extractedFields.location?.confidence || "missing"
                      ]
                    }`}
                  >
                    {extractedFields.soil_type?.value || extractedFields.location?.region ? "extracted" : "missing"}
                  </span>
                </div>
                <p className="mt-1.5 text-xs font-semibold text-slate-900">
                  {extractedFields.soil_type?.value || "Soil Type: Missing"}
                </p>
                <p className="mt-0.5 text-xs text-slate-600">
                  {extractedFields.location?.location_text || extractedFields.location?.region || "Location: Missing"}
                </p>
              </div>
            </div>

            {showRawText && (
              <pre className="mt-4 max-h-48 overflow-auto rounded-lg border border-loam-200 bg-slate-950 p-3 font-mono text-xs text-emerald-200">
                {extractionResult.extraction?.raw_text || "(No text extracted)"}
              </pre>
            )}
          </div>
        )}
      </section>

      {/* Step 2: Core NPK + pH, Soil Type, Location, Moisture & Optional Telemetry */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          onPredict();
        }}
        className="space-y-6"
      >
        {/* Core Nutrients Grid */}
        <section className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="inline-flex items-center gap-2 rounded-full bg-canopy-50 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-canopy-800">
                <SlidersHorizontal className="h-3.5 w-3.5" />
                Step 2 · Required Core Soil Chemistry
              </div>
              <h2 className="mt-2 font-serif text-2xl text-slate-900">
                Macronutrients (N, P, K) & Soil pH
              </h2>
            </div>
            <p className="text-xs text-slate-500">
              All 4 core parameters are required and validated against plausible agronomic bounds.
            </p>
          </div>

          <div className="mt-5 grid gap-4 md:grid-cols-2">
            {coreFieldKeys.map((key) =>
              features[key] ? (
                <NutrientSliderField
                  key={key}
                  spec={features[key]}
                  value={formData[key]}
                  onChange={(val) => updateField(key, val)}
                />
              ) : null
            )}
          </div>
        </section>

        {/* Soil Type, Geographical Location & Soil Moisture First-Class Panel */}
        <section className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="inline-flex items-center gap-2 rounded-full bg-terracotta-100 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-terracotta-600">
                <MapPin className="h-3.5 w-3.5" />
                Pedology, Geography & Moisture Context
              </div>
              <h2 className="mt-2 font-serif text-2xl text-slate-900">
                Soil Type, Geographical Location & Soil Moisture
              </h2>
            </div>
            <p className="text-xs text-slate-500">
              Optional — missing context is flagged transparently without blocking core NPK + pH predictions.
            </p>
          </div>

          <div className="mt-5 grid gap-5 lg:grid-cols-3">
            {/* Soil Type Card */}
            <div className="rounded-xl border border-loam-200 bg-loam-50/50 p-4">
              <div className="flex items-center justify-between">
                <label className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <Layers className="h-4 w-4 text-terracotta-600" />
                  Soil Type
                </label>
                <span
                  className={`h-3.5 w-3.5 rounded-full border border-white shadow ${
                    SOIL_SWATCHES[formData.soil_type] || "bg-slate-300"
                  }`}
                />
              </div>
              <p className="mt-1 text-xs text-slate-500">
                Includes Red, Black Cotton (Vertisol), Alluvial, Laterite, Sandy Loam, Clay Loam.
              </p>
              <select
                value={formData.soil_type}
                onChange={(e) => updateField("soil_type", e.target.value)}
                className="mt-3 w-full rounded-lg border border-loam-200 bg-white px-3 py-2 text-sm font-medium text-slate-900 outline-none focus:border-canopy-700 focus:ring-2 focus:ring-canopy-100"
              >
                <option value="Unknown">Not Specified (Optional)</option>
                {(schema?.soil_types || []).map((st) => (
                  <option key={st} value={st}>
                    {st}
                  </option>
                ))}
              </select>

              <div className="mt-3">
                <label className="text-xs font-medium text-slate-600">Soil Texture (Optional)</label>
                <select
                  value={formData.soil_texture}
                  onChange={(e) => updateField("soil_texture", e.target.value)}
                  className="mt-1 w-full rounded-lg border border-loam-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 outline-none focus:border-canopy-700"
                >
                  {(schema?.soil_textures || ["Unknown"]).map((tex) => (
                    <option key={tex} value={tex}>
                      {tex}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Geographical Location Card */}
            <div className="rounded-xl border border-loam-200 bg-loam-50/50 p-4">
              <label className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <MapPin className="h-4 w-4 text-canopy-700" />
                Geographical Location & Region
              </label>
              <p className="mt-1 text-xs text-slate-500">
                Select agro-climatic region and/or enter district, state, or farm location.
              </p>
              <select
                value={formData.region}
                onChange={(e) => updateField("region", e.target.value)}
                className="mt-3 w-full rounded-lg border border-loam-200 bg-white px-3 py-2 text-sm font-medium text-slate-900 outline-none focus:border-canopy-700 focus:ring-2 focus:ring-canopy-100"
              >
                <option value="Unknown">Not Specified (Optional)</option>
                {(schema?.regions || []).map((reg) => (
                  <option key={reg} value={reg}>
                    {reg}
                  </option>
                ))}
              </select>

              <div className="mt-3">
                <label className="text-xs font-medium text-slate-600">
                  District / State / Location Text
                </label>
                <input
                  type="text"
                  value={formData.location_text}
                  onChange={(e) => updateField("location_text", e.target.value)}
                  placeholder="e.g., Nagpur, Maharashtra or Ludhiana, Punjab"
                  className="mt-1 w-full rounded-lg border border-loam-200 bg-white px-3 py-1.5 text-xs text-slate-900 outline-none focus:border-canopy-700"
                />
              </div>
            </div>

            {/* Soil Moisture Card with Explicit Unit Selector */}
            <div className="rounded-xl border border-loam-200 bg-loam-50/50 p-4">
              <div className="flex items-center justify-between">
                <label className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <Droplets className="h-4 w-4 text-sky-700" />
                  Soil Moisture (Optional)
                </label>
                <span className="rounded bg-sky-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-800">
                  {formData.moisture_unit}
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-500">
                Units are kept explicit to avoid silent unit conflation across VWC, gravimetric %, and kPa tension.
              </p>

              <div className="mt-3 flex gap-2">
                <input
                  type="number"
                  step="any"
                  value={formData.moisture ?? ""}
                  onChange={(e) => updateField("moisture", e.target.value)}
                  placeholder="Optional"
                  className={`w-full rounded-lg border bg-white px-3 py-2 font-mono text-sm font-semibold outline-none focus:ring-2 ${
                    moistureOutOfTypical
                      ? "border-amber-400 text-amber-900 focus:ring-amber-100"
                      : "border-loam-200 text-slate-900 focus:border-canopy-700 focus:ring-canopy-100"
                  }`}
                />
                <select
                  value={formData.moisture_unit}
                  onChange={(e) => updateField("moisture_unit", e.target.value)}
                  className="w-40 shrink-0 rounded-lg border border-loam-200 bg-white px-2.5 py-2 font-mono text-xs font-semibold text-slate-800 outline-none focus:border-canopy-700"
                >
                  {(schema?.moisture_units || ["% VWC", "% Gravimetric", "kPa (Tension)"]).map((u) => (
                    <option key={u} value={u}>
                      {u}
                    </option>
                  ))}
                </select>
              </div>

              <p className="mt-2 text-[11px] text-slate-500">
                {currentMoistureSpec.note ||
                  "Single moisture readings vary by depth, irrigation, and recent rainfall."}
              </p>
              {formData.moisture_unit !== "% VWC" && formData.moisture !== "" && (
                <p className="mt-1.5 flex items-start gap-1 text-[11px] font-medium text-amber-800">
                  <Info className="mt-0.5 h-3 w-3 shrink-0" />
                  Preserved explicitly in {formData.moisture_unit}; model imputes training median % VWC rather than silently conflating scales.
                </p>
              )}
            </div>
          </div>

          {/* Additional Optional Soil & Climate Parameters */}
          <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-6">
            <div>
              <label className="text-xs font-semibold text-slate-700">EC (dS/m)</label>
              <input
                type="number"
                step="0.01"
                value={formData.EC ?? ""}
                onChange={(e) => updateField("EC", e.target.value)}
                placeholder="e.g. 0.45"
                className="mt-1 w-full rounded-lg border border-loam-200 bg-white px-3 py-1.5 font-mono text-sm outline-none focus:border-canopy-700"
              />
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-700">Organic Carbon (%)</label>
              <input
                type="number"
                step="0.01"
                value={formData.OC ?? ""}
                onChange={(e) => updateField("OC", e.target.value)}
                placeholder="e.g. 0.68"
                className="mt-1 w-full rounded-lg border border-loam-200 bg-white px-3 py-1.5 font-mono text-sm outline-none focus:border-canopy-700"
              />
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-700">Temperature (°C)</label>
              <input
                type="number"
                step="0.5"
                value={formData.temperature ?? ""}
                onChange={(e) => updateField("temperature", e.target.value)}
                placeholder="e.g. 26.5"
                className="mt-1 w-full rounded-lg border border-loam-200 bg-white px-3 py-1.5 font-mono text-sm outline-none focus:border-canopy-700"
              />
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-700">Rainfall (mm)</label>
              <input
                type="number"
                step="10"
                value={formData.rainfall ?? ""}
                onChange={(e) => updateField("rainfall", e.target.value)}
                placeholder="e.g. 850"
                className="mt-1 w-full rounded-lg border border-loam-200 bg-white px-3 py-1.5 font-mono text-sm outline-none focus:border-canopy-700"
              />
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-700">Cropping Season</label>
              <select
                value={formData.season}
                onChange={(e) => updateField("season", e.target.value)}
                className="mt-1 w-full rounded-lg border border-loam-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 outline-none focus:border-canopy-700"
              >
                {(schema?.seasons || ["Unknown"]).map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="text-xs font-semibold text-slate-700">Climate Zone</label>
              <select
                value={formData.climate_zone}
                onChange={(e) => updateField("climate_zone", e.target.value)}
                className="mt-1 w-full rounded-lg border border-loam-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 outline-none focus:border-canopy-700"
              >
                {(schema?.climate_zones || ["Unknown"]).map((cz) => (
                  <option key={cz} value={cz}>
                    {cz}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </section>

        {/* Action Bar */}
        <div className="flex flex-col gap-4 rounded-2xl border border-canopy-900/15 bg-canopy-950 p-5 text-white shadow-md sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:gap-4">
            <div>
              <label className="block text-[11px] font-mono uppercase tracking-wider text-emerald-200/80">
                Inference Classifier
              </label>
              <select
                value={formData.model_key || ""}
                onChange={(e) => updateField("model_key", e.target.value)}
                className="mt-1 rounded-lg border border-white/15 bg-canopy-900 px-3 py-1.5 text-sm font-medium text-white outline-none focus:border-emerald-300"
              >
                <option value="">
                  Auto-Selected Best ({evaluation?.best_model_key ? schema?.model_catalog?.[evaluation.best_model_key]?.name : "Validation Leader"})
                </option>
                {Object.entries(schema?.model_catalog || {}).map(([key, info]) => (
                  <option key={key} value={key}>
                    {info.name} — {info.role}
                  </option>
                ))}
              </select>
            </div>
            <p className="text-xs text-emerald-100/80">
              Uses the unified training-fitted preprocessing + calibrated classifier pipeline.
            </p>
          </div>

          <button
            type="submit"
            disabled={predicting}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-emerald-400 px-6 py-3 text-sm font-bold text-canopy-950 shadow transition hover:bg-emerald-300 disabled:opacity-60"
          >
            {predicting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running Pipeline...
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4" />
                Analyze Soil & Recommend Crop
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  );
}
