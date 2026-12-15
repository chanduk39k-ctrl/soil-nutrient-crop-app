import React from "react";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Droplets,
  Info,
  Layers,
  MapPin,
  ShieldAlert,
  Sprout,
} from "lucide-react";

export default function RecommendationInsights({ prediction, onBackToStudio }) {
  if (!prediction) {
    return (
      <div className="rounded-2xl border border-loam-200 bg-white p-10 text-center shadow-sm">
        <Sprout className="mx-auto h-10 w-10 text-canopy-700" />
        <h2 className="mt-3 font-serif text-2xl text-slate-900">
          No Crop Recommendation Generated Yet
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-slate-600">
          Enter N, P, K, and Soil pH (or upload a JPG/PNG/PDF soil report) in the Soil Report &
          Input Studio to generate a calibrated recommendation and agronomic risk audit.
        </p>
        <button
          type="button"
          onClick={onBackToStudio}
          className="mt-5 inline-flex items-center gap-2 rounded-xl bg-canopy-900 px-5 py-2.5 text-sm font-semibold text-white hover:bg-canopy-800"
        >
          <ArrowLeft className="h-4 w-4" />
          Go to Soil Input Studio
        </button>
      </div>
    );
  }

  const {
    predicted_crop,
    model_used,
    is_calibrated,
    ranked_candidates = [],
    input_summary = {},
    warnings = [],
    generalization_caveats = [],
    disclaimer,
  } = prediction;

  const topCandidate = ranked_candidates[0];

  return (
    <div className="space-y-6">
      {/* Hero Recommendation Card */}
      <section className="overflow-hidden rounded-2xl border border-canopy-900/15 bg-gradient-to-br from-canopy-950 via-canopy-900 to-canopy-800 p-6 text-white shadow-lg sm:p-8">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full bg-white/10 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-emerald-200">
              <Sprout className="h-3.5 w-3.5" />
              Primary Crop Recommendation
            </div>
            <h2 className="mt-3 font-serif text-4xl tracking-tight text-white sm:text-5xl">
              {predicted_crop}
            </h2>
            <p className="mt-2 max-w-xl text-sm text-emerald-100/85">
              Predicted by <span className="font-semibold text-white">{model_used?.name}</span>{" "}
              {model_used?.test_macro_f1 !== undefined && model_used?.test_macro_f1 !== null && (
                <span className="font-mono text-xs text-emerald-200">
                  (Held-out Test Macro-F1: {(model_used.test_macro_f1 * 100).toFixed(1)}%)
                </span>
              )}
            </p>
          </div>

          <div className="flex flex-col items-start gap-2 rounded-xl border border-white/15 bg-white/10 p-4 backdrop-blur sm:min-w-[260px]">
            <span className="font-mono text-[11px] uppercase tracking-wider text-emerald-200">
              {is_calibrated ? "Calibrated Probability Score" : "Model Output Score"}
            </span>
            <div className="font-mono text-3xl font-bold text-white">
              {is_calibrated && topCandidate?.confidence_pct !== null
                ? `${topCandidate.confidence_pct}%`
                : "Score Uncalibrated"}
            </div>
            <p className="text-[11px] text-emerald-100/80">{model_used?.calibration_note}</p>
          </div>
        </div>

        {/* Context Summary Strip: NPK + pH + Soil Type + Location + Moisture */}
        <div className="mt-6 grid gap-3 border-t border-white/15 pt-5 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl bg-white/10 p-3">
            <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-200">
              Core NPK & pH
            </span>
            <p className="mt-1 font-mono text-sm font-semibold text-white">
              N {input_summary.N} · P {input_summary.P} · K {input_summary.K} kg/ha · pH {input_summary.pH}
            </p>
          </div>

          <div className="rounded-xl bg-white/10 p-3">
            <span className="flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-emerald-200">
              <Layers className="h-3 w-3" /> Soil Type
            </span>
            <p className="mt-1 text-sm font-semibold text-white">
              {input_summary.soil_type || "Unknown"}
            </p>
            {input_summary.soil_type_custom && (
              <p className="text-[11px] text-amber-200">Custom: {input_summary.soil_type_custom}</p>
            )}
          </div>

          <div className="rounded-xl bg-white/10 p-3">
            <span className="flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-emerald-200">
              <MapPin className="h-3 w-3" /> Geographical Location
            </span>
            <p className="mt-1 text-sm font-semibold text-white">
              {input_summary.region || "Unknown"}
            </p>
            {input_summary.location_text && (
              <p className="truncate text-[11px] text-emerald-100/80">{input_summary.location_text}</p>
            )}
          </div>

          <div className="rounded-xl bg-white/10 p-3">
            <span className="flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-emerald-200">
              <Droplets className="h-3 w-3" /> Soil Moisture
            </span>
            <p className="mt-1 font-mono text-sm font-semibold text-white">
              {input_summary.moisture !== null && input_summary.moisture !== undefined
                ? `${input_summary.moisture} ${input_summary.moisture_unit || "% VWC"}`
                : "Not provided (Imputed)"}
            </p>
            {input_summary.moisture !== null && input_summary.moisture_unit !== "% VWC" && (
              <p className="text-[11px] text-amber-200">
                Explicit unit preserved (no silent VWC conflation)
              </p>
            )}
          </div>
        </div>
      </section>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Calibrated Candidate Ranking Bars */}
        <section className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm lg:col-span-7">
          <div className="flex items-center justify-between">
            <h3 className="font-serif text-xl text-slate-900">
              Ranked Crop Candidates
            </h3>
            <span className="rounded-full bg-canopy-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-canopy-800">
              {is_calibrated ? "Calibrated Probabilities" : "Uncalibrated"}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Top candidate crops ordered by model posterior probability across all classes in the active dataset.
          </p>

          <div className="mt-5 space-y-3.5">
            {ranked_candidates.map((cand) => {
              const pct = cand.confidence_pct ?? 0;
              const isTop = cand.rank === 1;
              return (
                <div key={cand.crop} className="space-y-1.5">
                  <div className="flex items-center justify-between text-sm">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs text-slate-400">#{cand.rank}</span>
                      <span className={`font-semibold ${isTop ? "text-canopy-900" : "text-slate-800"}`}>
                        {cand.crop}
                      </span>
                    </div>
                    <span className="font-mono text-xs font-semibold text-slate-700">
                      {cand.calibrated && cand.confidence_pct !== null ? `${cand.confidence_pct}%` : "N/A"}
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-loam-100">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        isTop ? "bg-canopy-700" : "bg-canopy-700/45"
                      }`}
                      style={{ width: `${cand.calibrated ? Math.max(pct, 2) : 100}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Detailed Input Telemetry Table */}
          <div className="mt-6 border-t border-loam-100 pt-4">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500">
              Full Input Telemetry Summary
            </h4>
            <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
              {[
                ["EC", input_summary.EC !== null ? `${input_summary.EC} dS/m` : "Imputed"],
                ["Organic Carbon", input_summary.OC !== null ? `${input_summary.OC} %` : "Imputed"],
                ["Soil Texture", input_summary.soil_texture || "Unknown"],
                ["Temperature", input_summary.temperature !== null ? `${input_summary.temperature} °C` : "Imputed"],
                ["Rainfall", input_summary.rainfall !== null ? `${input_summary.rainfall} mm` : "Imputed"],
                ["Season", input_summary.season || "Unknown"],
              ].map(([label, val]) => (
                <div key={label} className="rounded-lg bg-loam-50 px-3 py-2">
                  <span className="block text-[10px] text-slate-500">{label}</span>
                  <span className="font-mono font-semibold text-slate-800">{val}</span>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Warnings, Generalization Caveats & Guardrails */}
        <section className="space-y-4 lg:col-span-5">
          <div className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm">
            <h3 className="font-serif text-xl text-slate-900">
              Range, Missing-Context & Unit Warnings
            </h3>
            {warnings.length === 0 ? (
              <div className="mt-3 flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-900">
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700" />
                All core, soil-type, regional, and optional inputs fell cleanly within training bounds.
              </div>
            ) : (
              <div className="mt-3 space-y-2.5">
                {warnings.map((w, idx) => (
                  <div
                    key={idx}
                    className={`flex items-start gap-2.5 rounded-xl border p-3 text-xs ${
                      w.severity === "warning"
                        ? "border-amber-200 bg-amber-50 text-amber-950"
                        : "border-sky-200 bg-sky-50 text-sky-950"
                    }`}
                  >
                    {w.severity === "warning" ? (
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                    ) : (
                      <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-600" />
                    )}
                    <div>
                      <span className="font-mono text-[10px] font-bold uppercase tracking-wide opacity-75">
                        {w.code} · {w.field}
                      </span>
                      <p className="mt-0.5 leading-relaxed">{w.message}</p>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Regional, Soil Type & Moisture Generalization Caveats */}
          <div className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm">
            <h3 className="flex items-center gap-2 font-serif text-xl text-slate-900">
              <ShieldAlert className="h-5 w-5 text-terracotta-600" />
              Generalization & Field Limitations
            </h3>
            <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-700">
              {generalization_caveats.map((cav, idx) => (
                <li key={idx} className="rounded-lg bg-loam-50 px-3 py-2">
                  {cav}
                </li>
              ))}
            </ul>
          </div>
        </section>
      </div>

      {/* Decision-Support Agronomic Disclaimer */}
      <section className="rounded-2xl border border-amber-300/70 bg-amber-50/70 p-5 text-xs leading-relaxed text-amber-950">
        <div className="flex items-start gap-3">
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" />
          <div>
            <p className="font-bold uppercase tracking-wider text-amber-900">
              Agronomic Decision-Support Disclaimer
            </p>
            <p className="mt-1">{disclaimer}</p>
          </div>
        </div>
      </section>
    </div>
  );
}
