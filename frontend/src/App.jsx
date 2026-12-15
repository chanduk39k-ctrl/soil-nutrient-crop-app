import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  BarChart2,
  FlaskConical,
  Loader2,
  Sprout,
  UploadCloud,
} from "lucide-react";
import {
  extractSampleReport,
  extractSoilReport,
  fetchEvaluation,
  fetchSchema,
  predictCrop,
  trainModels,
  uploadDataset,
} from "./api";
import SoilInputStudio from "./components/SoilInputStudio";
import RecommendationInsights from "./components/RecommendationInsights";
import EvaluationLab from "./components/EvaluationLab";

const INITIAL_FORM = {
  N: 105,
  P: 48,
  K: 62,
  pH: 7.3,
  soil_type: "Black Soil / Black Cotton Soil",
  region: "Deccan Plateau",
  location_text: "Nagpur, Maharashtra",
  soil_texture: "Clayey",
  season: "Kharif (Monsoon)",
  climate_zone: "Semi-Arid",
  EC: 0.55,
  OC: 0.54,
  moisture: 38,
  moisture_unit: "% VWC",
  temperature: 28.5,
  rainfall: 760,
  model_key: "",
};

const TABS = [
  { id: "studio", label: "Soil Report & Input Studio", icon: UploadCloud },
  { id: "insights", label: "Crop Recommendation & Insights", icon: Sprout },
  { id: "lab", label: "Model Comparison & Evaluation Lab", icon: BarChart2 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("studio");
  const [schema, setSchema] = useState(null);
  const [evaluation, setEvaluation] = useState(null);
  const [formData, setFormData] = useState(INITIAL_FORM);
  const [extractionResult, setExtractionResult] = useState(null);
  const [prediction, setPrediction] = useState(null);

  const [loadingInitial, setLoadingInitial] = useState(true);
  const [extracting, setExtracting] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const [training, setTraining] = useState(false);
  const [errorBanner, setErrorBanner] = useState(null);

  useEffect(() => {
    async function bootstrap() {
      try {
        const [schemaData, evalData] = await Promise.all([fetchSchema(), fetchEvaluation()]);
        setSchema(schemaData);
        setEvaluation(evalData);
      } catch (err) {
        setErrorBanner(err.message || "Failed to connect to backend API.");
      } finally {
        setLoadingInitial(false);
      }
    }
    bootstrap();
  }, []);

  const applyExtractedToForm = (res) => {
    setExtractionResult(res);
    const s = res?.parsed?.suggested_payload;
    if (!s) return;
    setFormData((prev) => ({
      ...prev,
      N: s.N !== null && s.N !== undefined ? s.N : prev.N,
      P: s.P !== null && s.P !== undefined ? s.P : prev.P,
      K: s.K !== null && s.K !== undefined ? s.K : prev.K,
      pH: s.pH !== null && s.pH !== undefined ? s.pH : prev.pH,
      EC: s.EC !== null && s.EC !== undefined ? s.EC : "",
      OC: s.OC !== null && s.OC !== undefined ? s.OC : "",
      moisture: s.moisture !== null && s.moisture !== undefined ? s.moisture : "",
      moisture_unit: s.moisture_unit || "% VWC",
      temperature: s.temperature !== null && s.temperature !== undefined ? s.temperature : "",
      rainfall: s.rainfall !== null && s.rainfall !== undefined ? s.rainfall : "",
      soil_type: s.soil_type || "Unknown",
      soil_texture: s.soil_texture || "Unknown",
      region: s.region || "Unknown",
      location_text: s.location_text || "",
      season: s.season || "Unknown",
    }));
  };

  const handleExtractFile = async (file) => {
    setErrorBanner(null);
    setExtracting(true);
    try {
      const res = await extractSoilReport(file);
      applyExtractedToForm(res);
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setExtracting(false);
    }
  };

  const handleExtractSample = async (sampleName) => {
    setErrorBanner(null);
    setExtracting(true);
    try {
      const res = await extractSampleReport(sampleName);
      applyExtractedToForm(res);
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setExtracting(false);
    }
  };

  const toNullableFloat = (val) => {
    if (val === "" || val === null || val === undefined) return null;
    const n = Number(val);
    return Number.isNaN(n) ? null : n;
  };

  const handlePredict = async () => {
    setErrorBanner(null);
    setPredicting(true);
    try {
      const payload = {
        N: Number(formData.N),
        P: Number(formData.P),
        K: Number(formData.K),
        pH: Number(formData.pH),
        soil_type: formData.soil_type || "Unknown",
        region: formData.region || "Unknown",
        location_text: formData.location_text || null,
        soil_texture: formData.soil_texture || "Unknown",
        season: formData.season || "Unknown",
        climate_zone: formData.climate_zone || "Unknown",
        EC: toNullableFloat(formData.EC),
        OC: toNullableFloat(formData.OC),
        moisture: toNullableFloat(formData.moisture),
        moisture_unit: formData.moisture_unit || "% VWC",
        temperature: toNullableFloat(formData.temperature),
        rainfall: toNullableFloat(formData.rainfall),
        model_key: formData.model_key || null,
      };
      const res = await predictCrop(payload);
      setPrediction(res);
      setActiveTab("insights");
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setPredicting(false);
    }
  };

  const handleRetrain = async (datasetName) => {
    setErrorBanner(null);
    setTraining(true);
    try {
      const report = await trainModels(datasetName);
      setEvaluation(report);
      const updatedSchema = await fetchSchema();
      setSchema(updatedSchema);
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setTraining(false);
    }
  };

  const handleUploadDataset = async (file) => {
    setErrorBanner(null);
    setTraining(true);
    try {
      const res = await uploadDataset(file, true);
      if (res.evaluation) {
        setEvaluation(res.evaluation);
      }
      const updatedSchema = await fetchSchema();
      setSchema(updatedSchema);
    } catch (err) {
      setErrorBanner(err.message);
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="min-h-screen lab-grid-bg">
      {/* Editorial Scientific Header */}
      <header className="border-b border-loam-200 bg-white/90 backdrop-blur">
        <div className="mx-auto max-w-7xl px-4 py-5 sm:px-6 lg:px-8">
          <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
            <div>
              <div className="flex items-center gap-2.5">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-canopy-900 text-emerald-300 shadow-sm">
                  <FlaskConical className="h-5 w-5" />
                </div>
                <span className="font-mono text-xs font-semibold uppercase tracking-widest text-canopy-800">
                  TerraSense ML · Precision Agronomy Workbench
                </span>
              </div>
              <h1 className="mt-2 font-serif text-3xl tracking-tight text-slate-900 sm:text-4xl">
                Soil-Nutrient-Aware Crop Recommendation Framework
              </h1>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              {evaluation?.status === "trained" ? (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-xs">
                  <span className="block font-mono text-[10px] font-semibold uppercase text-emerald-700">
                    Active Best Model
                  </span>
                  <span className="font-semibold text-emerald-950">
                    {schema?.model_catalog?.[evaluation.best_model_key]?.name || evaluation.best_model_key}{" "}
                    ·{" "}
                    <span className="font-mono">
                      {(evaluation.models?.[evaluation.best_model_key]?.test_metrics?.macro_f1 * 100).toFixed(1)}% Macro-F1
                    </span>
                  </span>
                </div>
              ) : (
                <div className="rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs font-medium text-amber-900">
                  Models Untrained — Open Evaluation Lab to Train
                </div>
              )}
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="mt-5 flex flex-wrap gap-2">
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold transition ${
                    isActive
                      ? "bg-canopy-900 text-white shadow-sm"
                      : "bg-loam-100/70 text-slate-700 hover:bg-loam-200/70 hover:text-slate-900"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-7 sm:px-6 lg:px-8">
        {errorBanner && (
          <div className="mb-6 flex items-start justify-between gap-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900">
            <div className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
              <span>{errorBanner}</span>
            </div>
            <button
              type="button"
              onClick={() => setErrorBanner(null)}
              className="text-xs font-semibold text-red-700 hover:underline"
            >
              Dismiss
            </button>
          </div>
        )}

        {loadingInitial ? (
          <div className="flex items-center justify-center gap-3 py-20 text-canopy-900">
            <Loader2 className="h-6 w-6 animate-spin" />
            <span className="text-sm font-medium">Loading agronomic schema & evaluation artifacts...</span>
          </div>
        ) : (
          <>
            {activeTab === "studio" && (
              <SoilInputStudio
                schema={schema}
                formData={formData}
                setFormData={setFormData}
                extractionResult={extractionResult}
                onExtractFile={handleExtractFile}
                onExtractSample={handleExtractSample}
                extracting={extracting}
                onPredict={handlePredict}
                predicting={predicting}
                evaluation={evaluation}
              />
            )}

            {activeTab === "insights" && (
              <RecommendationInsights
                prediction={prediction}
                onBackToStudio={() => setActiveTab("studio")}
              />
            )}

            {activeTab === "lab" && (
              <EvaluationLab
                schema={schema}
                evaluation={evaluation}
                onRetrain={handleRetrain}
                onUploadDataset={handleUploadDataset}
                training={training}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
}
