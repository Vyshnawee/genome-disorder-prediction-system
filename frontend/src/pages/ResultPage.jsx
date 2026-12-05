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
  PlusCircle,
  Printer,
  ShieldAlert,
} from 'lucide-react'
import { toast } from 'sonner'
import LoadingSpinner from '../components/LoadingSpinner'
import PredictionBadge from '../components/PredictionBadge'
import { predictionApi } from '../services/api'
import {
  extractApiError,
  formatDateTime,
  formatPercent,
  triggerBlobDownload,
} from '../utils/formatters'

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

  const probData = Object.entries(prediction.class_probabilities || {}).map(([name, prob]) => ({
    name,
    probability: Number((Number(prob) * 100).toFixed(2)),
  }))

  const isLowConfidence = prediction.confidence_score < (prediction.confidence_threshold ?? 0.8)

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
              Model confidence ({formatPercent(prediction.confidence_score, 2)}) is below the configured{' '}
              {formatPercent(prediction.confidence_threshold ?? 0.8, 0)} decision threshold.
            </p>
          </div>
        </div>
      )}

      {/* Primary Outcome + Probability Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm space-y-5">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Predicted Genetic Disorder Category
            </p>
            <div className="mt-2">
              <PredictionBadge disorder={prediction.predicted_disorder} />
            </div>
            <p className="text-2xl font-extrabold text-[#102A43] mt-3">
              {prediction.predicted_disorder}
            </p>
          </div>

          <div>
            <div className="flex items-center justify-between text-sm mb-1.5">
              <span className="font-semibold text-slate-600">Model Confidence Score</span>
              <span className="font-bold text-[#102A43]">
                {formatPercent(prediction.confidence_score, 2)}
              </span>
            </div>
            <div className="w-full h-3 bg-slate-100 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${
                  isLowConfidence ? 'bg-amber-500' : 'bg-[#0D9488]'
                }`}
                style={{ width: `${Math.min(100, prediction.confidence_score * 100)}%` }}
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
              <p className="text-slate-400">Model &amp; Version</p>
              <p className="font-semibold text-[#102A43] mt-0.5">
                {prediction.model_name} (v{prediction.model_version})
              </p>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
          <h3 className="text-base font-bold text-[#102A43] mb-1">Class Probability Distribution</h3>
          <p className="text-xs text-slate-400 mb-4">Posterior probability (%) across target classes</p>
          <div className="h-56">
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
      </div>

      {/* Patient Input Summary */}
      <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
        <h3 className="text-base font-bold text-[#102A43] mb-4">Patient Input Summary (12 Features)</h3>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-4">
          {Object.entries(prediction.input_features || {}).map(([key, value]) => (
            <div key={key} className="rounded-xl bg-[#F8FAFC] border border-slate-200/70 p-3.5">
              <p className="text-xs font-medium text-slate-500">{key}</p>
              <p className="text-base font-bold text-[#102A43] mt-0.5">{String(value)}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Statistical Disclaimer */}
      <div className="bg-slate-100 border border-slate-200 rounded-2xl p-4 flex items-start gap-3 text-slate-700">
        {isLowConfidence ? (
          <ShieldAlert className="w-5 h-5 text-[#102A43] shrink-0 mt-0.5" />
        ) : (
          <Info className="w-5 h-5 text-[#0D9488] shrink-0 mt-0.5" />
        )}
        <p className="text-xs sm:text-sm leading-relaxed">
          <strong>Statistical Disclaimer:</strong>{' '}
          {prediction.disclaimer ||
            'This output is a statistical model prediction, not a confirmed medical diagnosis.'}{' '}
          Do not treat statistical class probabilities as standalone treatment guidance.
        </p>
      </div>
    </div>
  )
}
