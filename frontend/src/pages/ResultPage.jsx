import { useEffect, useState } from 'react'
import { Link, useLocation, useParams } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  AlertTriangle,
  BookmarkCheck,
  Download,
  Info,
  Microscope,
  PlusCircle,
  Printer,
  ShieldAlert,
} from 'lucide-react'
import { toast } from 'sonner'
import LoadingSpinner from '../components/LoadingSpinner'
import PredictionBadge from '../components/PredictionBadge'
import ShapExplanationCard from '../components/ShapExplanationCard'
import { predictionApi } from '../services/api'
import {
  extractApiError,
  formatDateTime,
  formatPercent,
  triggerBlobDownload,
} from '../utils/formatters'

const DISEASE_BAR_COLORS = ['#0D9488', '#102A43', '#0284C7', '#0F766E']

const BINARY_VALUE_LABELS = {
  Gender: { 0: 'Female (0)', 1: 'Male (1)' },
  Family_History: { 0: 'No (0)', 1: 'Yes (1)' },
  p53_Mutation: { 0: 'Absent (0)', 1: 'Present (1)' },
}

function formatFeatureDisplayValue(key, value) {
  const mapping = BINARY_VALUE_LABELS[key]
  if (mapping && (value === 0 || value === 1 || value === '0' || value === '1')) {
    return mapping[Number(value)]
  }
  return String(value)
}

export default function ResultPage() {
  const { id } = useParams()
  const location = useLocation()
  const [prediction, setPrediction] = useState(location.state?.prediction || null)
  const [loading, setLoading] = useState(!location.state?.prediction)
  const [downloading, setDownloading] = useState(false)
  const [savedNotice, setSavedNotice] = useState(true)

  useEffect(() => {
    if (prediction && String(prediction.id) === String(id)) return
    setLoading(true)
    predictionApi
      .getById(id)
      .then(({ data }) => setPrediction(data))
      .catch((err) => toast.error(extractApiError(err, 'Unable to load prediction result')))
      .finally(() => setLoading(false))
  }, [id, prediction])

  const handleDownloadPdf = async () => {
    if (!prediction) return
    setDownloading(true)
    try {
      const { data } = await predictionApi.downloadReport(prediction.id)
      triggerBlobDownload(
        data,
        `AGDPM_Report_${prediction.patient_reference}_${prediction.id}.pdf`
      )
      toast.success('PDF report downloaded')
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to download PDF report'))
    } finally {
      setDownloading(false)
    }
  }

  const handleSaveConfirm = () => {
    setSavedNotice(true)
    toast.success(`Result #${prediction.id} (${prediction.patient_reference}) is saved in Prediction History`)
  }

  if (loading) {
    return <LoadingSpinner label="Loading prediction report..." />
  }

  if (!prediction) {
    return (
      <div className="bg-white rounded-2xl border border-slate-200 p-8 text-center">
        <p className="text-slate-600">Prediction record not found.</p>
        <Link to="/predict" className="inline-block mt-4 text-sm font-semibold text-[#0D9488] hover:underline">
          Start a New Prediction
        </Link>
      </div>
    )
  }

  const geneticClassification =
    prediction.genetic_disorder_classification || prediction.predicted_disorder
  const classificationConfidence =
    prediction.classification_confidence ?? prediction.confidence_score
  const classificationProbs =
    prediction.classification_probabilities || prediction.class_probabilities || {}
  const threshold = prediction.confidence_threshold ?? 0.8

  const probData = Object.entries(classificationProbs).map(([name, prob]) => ({
    name,
    probability: Number((Number(prob) * 100).toFixed(2)),
  }))

  const diseaseProbs = prediction.disease_probabilities || {}
  const diseaseProbData = Object.entries(diseaseProbs)
    .map(([name, prob]) => ({
      name,
      probability: Number((Number(prob) * 100).toFixed(2)),
    }))
    .sort((a, b) => b.probability - a.probability)

  const isStage2Classifier = prediction.disease_prediction_basis === 'stage2_classifier'
  const isSingleSubclassFallback =
    prediction.disease_prediction_basis === 'dataset_single_subclass'
  const isLowConfidence =
    Boolean(prediction.low_confidence) ||
    classificationConfidence < threshold ||
    (isStage2Classifier &&
      prediction.disease_confidence !== null &&
      prediction.disease_confidence !== undefined &&
      prediction.disease_confidence < threshold)

  return (
    <div className="space-y-6">
      {/* Actions Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 no-print">
        <div>
          <h2 className="text-2xl font-bold text-[#102A43]">Prediction Result &amp; Clinical Summary</h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Record #{prediction.id} · Patient Reference: <strong>{prediction.patient_reference}</strong>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleSaveConfirm}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-[#102A43]"
          >
            <BookmarkCheck className="w-4 h-4 text-[#0D9488]" />
            {savedNotice ? 'Saved in History' : 'Save Result'}
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-[#102A43]"
          >
            <Printer className="w-4 h-4" />
            Print Result
          </button>
          <button
            type="button"
            onClick={handleDownloadPdf}
            disabled={downloading}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#102A43] hover:bg-[#0B1E30] text-white text-xs font-semibold disabled:opacity-60"
          >
            <Download className="w-4 h-4" />
            {downloading ? 'Generating PDF...' : 'Download PDF Report'}
          </button>
          <Link
            to="/predict"
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-xs font-semibold"
          >
            <PlusCircle className="w-4 h-4" />
            New Prediction
          </Link>
        </div>
      </div>

      {/* Low-Confidence Warning if < 0.80 */}
      {isLowConfidence && (
        <div className="bg-amber-50 border border-amber-300 rounded-2xl p-4 flex items-start gap-3 text-amber-900">
          <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-sm">
              Low-confidence prediction. Further clinical evaluation is recommended.
            </p>
            <p className="text-xs text-amber-800 mt-0.5">
              Classification confidence ({formatPercent(classificationConfidence, 2)})
              {isStage2Classifier && prediction.disease_confidence !== null && prediction.disease_confidence !== undefined
                ? ` / Disease confidence (${formatPercent(prediction.disease_confidence, 2)})`
                : ''}{' '}
              compared against the {formatPercent(threshold, 0)} decision threshold.
            </p>
          </div>
        </div>
      )}

      {/* Hierarchical Primary Outcomes: Stage 1 + Stage 2 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Stage 1 Card */}
        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm space-y-5">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Stage 1 · Genetic Classification
            </p>
            <div className="mt-2">
              <PredictionBadge disorder={geneticClassification} />
            </div>
            <p className="text-2xl font-extrabold text-[#102A43] mt-3">
              {geneticClassification}
            </p>
          </div>

          <div>
            <div className="flex items-center justify-between text-sm mb-1.5">
              <span className="font-semibold text-slate-600">Classification Confidence</span>
              <span className="font-bold text-[#102A43]">
                {formatPercent(classificationConfidence, 2)}
              </span>
            </div>
            <div className="w-full h-3 bg-slate-100 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${
                  classificationConfidence < threshold ? 'bg-amber-500' : 'bg-[#102A43]'
                }`}
                style={{ width: `${Math.min(100, classificationConfidence * 100)}%` }}
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4 pt-3 border-t border-slate-100 text-xs">
            <div>
              <p className="text-slate-400">Prediction Timestamp</p>
              <p className="font-semibold text-[#102A43] mt-0.5">
                {formatDateTime(prediction.created_at)}
              </p>
            </div>
            <div>
              <p className="text-slate-400">Stage 1 Model &amp; Version</p>
              <p className="font-semibold text-[#102A43] mt-0.5">
                {prediction.model_name} (v{prediction.model_version})
              </p>
            </div>
          </div>
        </div>

        {/* Stage 2 Card */}
        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm space-y-5">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Stage 2 · Predicted Disease
            </p>
            <div className="mt-2">
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-teal-50 text-[#0F766E] border border-teal-200">
                <Microscope className="w-3.5 h-3.5" />
                {isStage2Classifier
                  ? 'Single-Gene Subclass Classifier'
                  : isSingleSubclassFallback
                    ? 'Multifactorial Dataset Subclass'
                    : 'Specific Disease'}
              </span>
            </div>
            <p className="text-2xl font-extrabold text-[#0D9488] mt-3">
              {prediction.predicted_disease || 'Not recorded'}
            </p>
          </div>

          {prediction.disease_confidence !== null && prediction.disease_confidence !== undefined && (
            <div>
              <div className="flex items-center justify-between text-sm mb-1.5">
                <span className="font-semibold text-slate-600">Disease Confidence</span>
                <span className="font-bold text-[#102A43]">
                  {formatPercent(prediction.disease_confidence, 2)}
                </span>
              </div>
              <div className="w-full h-3 bg-slate-100 rounded-full overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all ${
                    isStage2Classifier && prediction.disease_confidence < threshold
                      ? 'bg-amber-500'
                      : 'bg-[#0D9488]'
                  }`}
                  style={{ width: `${Math.min(100, prediction.disease_confidence * 100)}%` }}
                />
              </div>
            </div>
          )}

          <div className="pt-3 border-t border-slate-100 text-xs space-y-1">
            {isSingleSubclassFallback ? (
              <p className="text-slate-500 leading-relaxed">
                <strong>Note:</strong> In the training dataset, <em>Breast Cancer</em> is the sole
                subclass represented under <em>Multifactorial genetic disorder</em> (205/205 records),
                so Stage 2 single-gene subclass classification is not executed for this branch.
              </p>
            ) : (
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <p className="text-slate-400">Stage 2 Classifier</p>
                  <p className="font-semibold text-[#102A43] mt-0.5">
                    {prediction.disease_model_name || 'Disease Classifier'} (v
                    {prediction.disease_model_version || prediction.model_version})
                  </p>
                </div>
                <div>
                  <p className="text-slate-400">Evaluated Subclasses</p>
                  <p className="font-semibold text-[#102A43] mt-0.5">4 Single-Gene Diseases</p>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Probability Distributions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
          <h3 className="text-base font-bold text-[#102A43] mb-1">
            Genetic Classification Probability Distribution
          </h3>
          <p className="text-xs text-slate-400 mb-4">
            Stage 1 posterior probability (%) across broad genetic categories
          </p>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={probData} layout="vertical" margin={{ left: 20, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 12 }} unit="%" />
                <YAxis type="category" dataKey="name" width={175} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val) => `${val}%`} />
                <Bar dataKey="probability" radius={[0, 8, 8, 0]}>
                  {probData.map((entry, idx) => (
                    <Cell key={entry.name} fill={idx === 0 ? '#102A43' : '#0D9488'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
          <h3 className="text-base font-bold text-[#102A43] mb-1">
            Disease-Level Probability Distribution
          </h3>
          <p className="text-xs text-slate-400 mb-4">
            {isSingleSubclassFallback
              ? 'Single multifactorial disease subclass represented in dataset'
              : 'Stage 2 conditional probability (%) across single-gene diseases'}
          </p>
          {diseaseProbData.length > 0 ? (
            <div className="space-y-4">
              {diseaseProbData.length > 1 && (
                <div className="h-44">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={diseaseProbData} layout="vertical" margin={{ left: 10, right: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 12 }} unit="%" />
                      <YAxis type="category" dataKey="name" width={140} tick={{ fontSize: 11 }} />
                      <Tooltip formatter={(val) => `${val}%`} />
                      <Bar dataKey="probability" radius={[0, 8, 8, 0]}>
                        {diseaseProbData.map((entry, idx) => (
                          <Cell
                            key={entry.name}
                            fill={DISEASE_BAR_COLORS[idx % DISEASE_BAR_COLORS.length]}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
              <div className="space-y-2.5">
                {diseaseProbData.map((item) => (
                  <div key={item.name}>
                    <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                      <span>{item.name}</span>
                      <span className="font-bold text-[#102A43]">{item.probability}%</span>
                    </div>
                    <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-[#0D9488] rounded-full"
                        style={{ width: `${Math.min(100, item.probability)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-400">No disease-level distribution stored for this record.</p>
          )}
        </div>
      </div>

      {/* SHAP Explainability Section */}
      {prediction.shap_explanations && (
        <div className="space-y-4">
          <div>
            <h3 className="text-lg font-bold text-[#102A43]">
              SHAP Model Explainability (Feature Contributions)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Exact SHAP feature attributions computed on preprocessed model inputs without altering predictions or probabilities.
            </p>
          </div>
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
            <ShapExplanationCard
              explanation={prediction.shap_explanations.stage1}
              accent="navy"
            />
            {prediction.shap_explanations.stage2 ? (
              <ShapExplanationCard
                explanation={prediction.shap_explanations.stage2}
                accent="teal"
              />
            ) : (
              isSingleSubclassFallback && (
                <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm flex flex-col justify-center space-y-2">
                  <h4 className="text-base font-bold text-[#102A43]">
                    Stage 2 SHAP Explainability Not Applicable
                  </h4>
                  <p className="text-sm text-slate-600 leading-relaxed">
                    Stage 2 SHAP explanations are generated only when the Stage 2 single-gene disease classifier runs.
                    Because Stage 1 predicted <strong>Multifactorial genetic disorder</strong>, <em>Breast Cancer</em> is mapped directly as the sole multifactorial subclass present in the training dataset.
                  </p>
                </div>
              )
            )}
          </div>
        </div>
      )}

      {/* Patient Input Summary */}
      <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
        <h3 className="text-base font-bold text-[#102A43] mb-4">Patient Input Summary (12 Features)</h3>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-4">
          {Object.entries(prediction.input_features || {}).map(([key, value]) => (
            <div key={key} className="rounded-xl bg-[#F8FAFC] border border-slate-200/70 p-3.5">
              <p className="text-xs font-medium text-slate-500">{key}</p>
              <p className="text-base font-bold text-[#102A43] mt-0.5">
                {formatFeatureDisplayValue(key, value)}
              </p>
            </div>
          ))}
        </div>
      </div>

      {/* Medical Disclaimer */}
      <div className="bg-slate-100 border border-slate-200 rounded-2xl p-4 flex items-start gap-3 text-slate-700">
        {isLowConfidence ? (
          <ShieldAlert className="w-5 h-5 text-[#102A43] shrink-0 mt-0.5" />
        ) : (
          <Info className="w-5 h-5 text-[#0D9488] shrink-0 mt-0.5" />
        )}
        <p className="text-xs sm:text-sm leading-relaxed">
          <strong>Medical Disclaimer:</strong>{' '}
          {prediction.disclaimer ||
            'This output is a statistical prediction generated by an academic machine learning system based on selected clinical and biomarker features, not a confirmed medical diagnosis.'}{' '}
          Predictions require validation by qualified healthcare professionals and appropriate clinical testing.
        </p>
      </div>
    </div>
  )
}
