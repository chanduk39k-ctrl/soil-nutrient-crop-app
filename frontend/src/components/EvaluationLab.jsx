import React, { useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Award,
  BarChart3,
  CheckCircle2,
  Database,
  Layers,
  Loader2,
  MapPin,
  RefreshCw,
  ShieldCheck,
  Upload,
} from "lucide-react";

function pct(val) {
  if (val === null || val === undefined) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

export default function EvaluationLab({
  schema,
  evaluation,
  onRetrain,
  onUploadDataset,
  training,
}) {
  const csvInputRef = useRef(null);
  const [selectedDataset, setSelectedDataset] = useState("");
  const [inspectedModelKey, setInspectedModelKey] = useState(null);
  const [subgroupTab, setSubgroupTab] = useState("soil_type");

  const modelsMap = evaluation?.models || {};
  const modelKeys = Object.keys(modelsMap);
  const activeModelKey =
    (inspectedModelKey && modelsMap[inspectedModelKey] ? inspectedModelKey : null) ||
    evaluation?.best_model_key ||
    modelKeys[0];

  const activeModel = activeModelKey ? modelsMap[activeModelKey] : null;

  const maxMatrixVal = useMemo(() => {
    const matrix = activeModel?.confusion_matrix?.matrix || [];
    let maxV = 1;
    for (const row of matrix) {
      for (const cell of row) {
        if (cell > maxV) maxV = cell;
      }
    }
    return maxV;
  }, [activeModel]);

  const handleCsvChange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await onUploadDataset(file);
    e.target.value = "";
  };

  if (!evaluation || evaluation.status === "untrained") {
    return (
      <div className="rounded-2xl border border-loam-200 bg-white p-8 text-center shadow-sm">
        <Database className="mx-auto h-10 w-10 text-canopy-700" />
        <h2 className="mt-3 font-serif text-2xl text-slate-900">
          No Trained Models or Held-Out Benchmarks Yet
        </h2>
        <p className="mx-auto mt-2 max-w-xl text-sm text-slate-600">
          Metrics are never fabricated or hardcoded. Train the 5-classifier anti-leakage pipeline on
          the reference agronomic dataset or upload your own labeled CSV dataset to compute real
          Accuracy, Precision, Recall, Macro-F1, Confusion Matrix, and subgroup breakdowns.
        </p>
        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          <button
            type="button"
            disabled={training}
            onClick={() => onRetrain(null)}
            className="inline-flex items-center gap-2 rounded-xl bg-canopy-900 px-5 py-2.5 text-sm font-semibold text-white hover:bg-canopy-800 disabled:opacity-60"
          >
            {training ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
            Train 5 Classifiers on Reference Dataset
          </button>
          <button
            type="button"
            disabled={training}
            onClick={() => csvInputRef.current?.click()}
            className="inline-flex items-center gap-2 rounded-xl border border-loam-300 bg-white px-5 py-2.5 text-sm font-semibold text-slate-800 hover:bg-loam-50"
          >
            <Upload className="h-4 w-4" />
            Upload Custom Labeled CSV
          </button>
          <input ref={csvInputRef} type="file" accept=".csv" className="hidden" onChange={handleCsvChange} />
        </div>
      </div>
    );
  }

  const subgroupRows =
    subgroupTab === "soil_type"
      ? activeModel?.subgroup_breakdown?.by_soil_type || []
      : activeModel?.subgroup_breakdown?.by_region || [];

  return (
    <div className="space-y-6">
      {/* Dataset & Anti-Leakage Verification Banner */}
      <section className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-emerald-800">
              <ShieldCheck className="h-3.5 w-3.5" />
              Strict Anti-Leakage Partitioning Verified
            </div>
            <h2 className="mt-2 font-serif text-2xl text-slate-900">
              Model Comparison & Evaluation Lab
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              Dataset: <span className="font-mono font-semibold">{evaluation.dataset?.dataset_name}</span> ·{" "}
              {evaluation.dataset?.n_rows} rows · {evaluation.dataset?.n_crops} crop classes · Split:{" "}
              <span className="font-mono">
                {evaluation.anti_leakage_protocol?.train_rows} train /{" "}
                {evaluation.anti_leakage_protocol?.val_rows} val /{" "}
                {evaluation.anti_leakage_protocol?.test_rows} held-out test
              </span>
              {evaluation.dataset?.moisture_present && (
                <span>
                  {" "}
                  · Soil Moisture coverage: <span className="font-mono">{evaluation.dataset?.moisture_coverage_pct}%</span> ({evaluation.dataset?.moisture_unit})
                </span>
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
              className="rounded-lg border border-loam-200 bg-loam-50 px-3 py-2 text-xs font-medium text-slate-800 outline-none focus:border-canopy-700"
            >
              <option value="">Active: {evaluation.dataset?.dataset_name}</option>
              {(schema?.datasets || []).map((ds) => (
                <option key={ds.name} value={ds.name}>
                  {ds.label}
                </option>
              ))}
            </select>

            <button
              type="button"
              disabled={training}
              onClick={() => onRetrain(selectedDataset || null)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-canopy-900 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-canopy-800 disabled:opacity-60"
            >
              {training ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
              Retrain All 5 Models
            </button>

            <button
              type="button"
              disabled={training}
              onClick={() => csvInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-loam-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-loam-50 disabled:opacity-60"
            >
              <Upload className="h-3.5 w-3.5" />
              Upload CSV
            </button>
            <input ref={csvInputRef} type="file" accept=".csv" className="hidden" onChange={handleCsvChange} />
          </div>
        </div>

        <div className="mt-4 rounded-xl border border-loam-200 bg-loam-50/70 px-4 py-2.5 text-xs text-slate-700">
          <span className="font-semibold text-slate-900">Pipeline Protocol:</span>{" "}
          {evaluation.anti_leakage_protocol?.preprocessing} · Selection criterion:{" "}
          <span className="font-mono">{evaluation.anti_leakage_protocol?.model_selection_criterion}</span>
        </div>
      </section>

      {/* 5-Classifier Comparison Table */}
      <section className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="font-serif text-xl text-slate-900">
              Held-Out Test Benchmark Across All 5 Classifiers
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Click any classifier row to inspect its Confusion Matrix, Feature Importances, and Soil/Regional breakdowns.
            </p>
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[760px] text-left text-sm">
            <thead>
              <tr className="border-b border-loam-200 text-[11px] font-mono uppercase tracking-wider text-slate-500">
                <th className="py-2.5 pr-4">Classifier</th>
                <th className="px-3 py-2.5">Val Macro-F1</th>
                <th className="px-3 py-2.5">Test Accuracy</th>
                <th className="px-3 py-2.5">Precision (W)</th>
                <th className="px-3 py-2.5">Recall (W)</th>
                <th className="px-3 py-2.5">F1 (W)</th>
                <th className="px-3 py-2.5">Macro-F1</th>
                <th className="px-3 py-2.5">Log-Loss</th>
                <th className="pl-3 py-2.5 text-right">Fit Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-loam-100">
              {modelKeys.map((key) => {
                const m = modelsMap[key];
                const isBest = key === evaluation.best_model_key;
                const isInspected = key === activeModelKey;
                const tm = m.test_metrics || {};
                const vm = m.validation_metrics || {};
                return (
                  <tr
                    key={key}
                    onClick={() => setInspectedModelKey(key)}
                    className={`cursor-pointer transition ${
                      isInspected ? "bg-canopy-50/75" : "hover:bg-loam-50"
                    }`}
                  >
                    <td className="py-3 pr-4">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-slate-900">{m.name}</span>
                        {isBest && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-canopy-900 px-2 py-0.5 text-[10px] font-semibold text-white">
                            <Award className="h-3 w-3" /> Selected
                          </span>
                        )}
                      </div>
                      <span className="text-xs text-slate-500">{m.role}</span>
                    </td>
                    <td className="px-3 py-3 font-mono text-xs text-slate-600">{pct(vm.macro_f1)}</td>
                    <td className="px-3 py-3 font-mono font-semibold text-slate-900">{pct(tm.accuracy)}</td>
                    <td className="px-3 py-3 font-mono text-xs text-slate-700">{pct(tm.precision_weighted)}</td>
                    <td className="px-3 py-3 font-mono text-xs text-slate-700">{pct(tm.recall_weighted)}</td>
                    <td className="px-3 py-3 font-mono text-xs text-slate-700">{pct(tm.f1_weighted)}</td>
                    <td className="px-3 py-3 font-mono font-bold text-canopy-800">{pct(tm.macro_f1)}</td>
                    <td className="px-3 py-3 font-mono text-xs text-slate-600">
                      {tm.log_loss !== null && tm.log_loss !== undefined ? tm.log_loss.toFixed(3) : "—"}
                    </td>
                    <td className="pl-3 py-3 text-right font-mono text-xs text-slate-500">
                      {m.train_duration_sec}s
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Feature Importance + Subgroup Performance Breakdown */}
      {activeModel && (
        <div className="grid gap-6 lg:grid-cols-12">
          {/* Permutation Feature Importance */}
          <section className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm lg:col-span-5">
            <div className="flex items-center gap-2">
              <BarChart3 className="h-5 w-5 text-canopy-700" />
              <h3 className="font-serif text-xl text-slate-900">
                Feature Importance ({activeModel.name})
              </h3>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Leakage-free permutation Macro-F1 drop measured strictly on the validation split.
            </p>
            <div className="mt-4 space-y-2.5">
              {(activeModel.feature_importances || []).slice(0, 10).map((fi) => {
                const topImp = activeModel.feature_importances?.[0]?.importance_mean || 0.001;
                const widthPct = topImp > 0 ? Math.round((fi.importance_mean / topImp) * 100) : 0;
                return (
                  <div key={fi.feature} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono font-semibold text-slate-800">{fi.feature}</span>
                      <span className="font-mono text-slate-500">{fi.importance_mean.toFixed(4)}</span>
                    </div>
                    <div className="h-2 w-full rounded-full bg-loam-100">
                      <div
                        className="h-full rounded-full bg-canopy-700"
                        style={{ width: `${Math.max(widthPct, fi.importance_mean > 0 ? 4 : 0)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Subgroup Breakdown by Soil Type & Geographical Region */}
          <section className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm lg:col-span-7">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="font-serif text-xl text-slate-900">
                  Subgroup Held-Out Performance Breakdown
                </h3>
                <p className="text-xs text-slate-500">
                  Inspect how {activeModel.name} generalizes across soil groups and geographical regions.
                </p>
              </div>
              <div className="inline-flex rounded-lg border border-loam-200 bg-loam-50 p-1">
                <button
                  type="button"
                  onClick={() => setSubgroupTab("soil_type")}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold transition ${
                    subgroupTab === "soil_type"
                      ? "bg-canopy-900 text-white"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  <Layers className="h-3.5 w-3.5" /> Soil Type
                </button>
                <button
                  type="button"
                  onClick={() => setSubgroupTab("region")}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold transition ${
                    subgroupTab === "region"
                      ? "bg-canopy-900 text-white"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  <MapPin className="h-3.5 w-3.5" /> Region
                </button>
              </div>
            </div>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-loam-200 font-mono uppercase text-slate-500">
                    <th className="py-2 pr-3">{subgroupTab === "soil_type" ? "Soil Type" : "Region"}</th>
                    <th className="px-2 py-2">Train n</th>
                    <th className="px-2 py-2">Test n</th>
                    <th className="px-2 py-2">Accuracy</th>
                    <th className="px-2 py-2">Macro-F1</th>
                    <th className="pl-2 py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-loam-100">
                  {subgroupRows.map((row) => (
                    <tr key={row.group}>
                      <td className="py-2.5 pr-3 font-semibold text-slate-900">{row.group}</td>
                      <td className="px-2 py-2.5 font-mono text-slate-600">{row.train_support}</td>
                      <td className="px-2 py-2.5 font-mono text-slate-600">{row.test_support}</td>
                      <td className="px-2 py-2.5 font-mono font-semibold text-slate-900">
                        {pct(row.accuracy)}
                      </td>
                      <td className="px-2 py-2.5 font-mono font-semibold text-canopy-800">
                        {pct(row.macro_f1)}
                      </td>
                      <td className="pl-2 py-2.5">
                        {row.low_support_warning ? (
                          <span className="inline-flex items-center gap-1 rounded bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                            <AlertTriangle className="h-3 w-3" /> Low Support
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-800">
                            <CheckCircle2 className="h-3 w-3" /> Representative
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* Held-Out Confusion Matrix + Per-Class Metrics */}
      {activeModel && (
        <section className="rounded-2xl border border-loam-200 bg-white p-6 shadow-sm">
          <div className="flex items-center gap-2">
            <Activity className="h-5 w-5 text-canopy-700" />
            <h3 className="font-serif text-xl text-slate-900">
              Held-Out Test Confusion Matrix & Per-Class Metrics — {activeModel.name}
            </h3>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Rows = true held-out crop labels; Columns = predicted crop labels.
          </p>

          <div className="mt-5 grid gap-6 xl:grid-cols-12">
            <div className="overflow-x-auto xl:col-span-8">
              <table className="border-collapse font-mono text-[11px]">
                <thead>
                  <tr>
                    <th className="p-1.5 text-left text-slate-500">True \ Pred</th>
                    {activeModel.confusion_matrix.labels.map((lbl) => (
                      <th
                        key={lbl}
                        className="max-w-[72px] truncate p-1.5 text-center text-slate-600"
                        title={lbl}
                      >
                        {lbl.slice(0, 7)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {activeModel.confusion_matrix.matrix.map((row, rIdx) => {
                    const rowLabel = activeModel.confusion_matrix.labels[rIdx];
                    return (
                      <tr key={rowLabel}>
                        <td className="whitespace-nowrap pr-2 font-semibold text-slate-800">
                          {rowLabel}
                        </td>
                        {row.map((cell, cIdx) => {
                          const isDiag = rIdx === cIdx;
                          const alpha = cell > 0 ? 0.14 + 0.78 * (cell / maxMatrixVal) : 0;
                          const bg = isDiag
                            ? `rgba(24, 57, 43, ${alpha})`
                            : cell > 0
                            ? `rgba(184, 93, 59, ${alpha})`
                            : "#FAF8F4";
                          const textColor = alpha > 0.52 ? "#FFFFFF" : "#1E293B";
                          return (
                            <td
                              key={`${rIdx}-${cIdx}`}
                              title={`True: ${rowLabel} | Pred: ${activeModel.confusion_matrix.labels[cIdx]} | Count: ${cell}`}
                              style={{ backgroundColor: bg, color: textColor }}
                              className="h-8 w-10 border border-white text-center font-semibold"
                            >
                              {cell}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="overflow-x-auto xl:col-span-4">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-loam-200 font-mono uppercase text-slate-500">
                    <th className="py-1.5">Crop</th>
                    <th className="px-2 py-1.5">Prec</th>
                    <th className="px-2 py-1.5">Rec</th>
                    <th className="px-2 py-1.5">F1</th>
                    <th className="py-1.5 text-right">n</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-loam-100 font-mono">
                  {(activeModel.per_class_metrics || []).map((c) => (
                    <tr key={c.crop}>
                      <td className="py-1.5 font-sans font-semibold text-slate-800">{c.crop}</td>
                      <td className="px-2 py-1.5">{pct(c.precision)}</td>
                      <td className="px-2 py-1.5">{pct(c.recall)}</td>
                      <td className="px-2 py-1.5 font-semibold text-canopy-800">{pct(c.f1)}</td>
                      <td className="py-1.5 text-right text-slate-500">{c.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
