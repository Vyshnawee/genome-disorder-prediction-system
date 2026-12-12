import { useState } from 'react'
import { AlertTriangle, Download, FileSpreadsheet, Loader2, UploadCloud } from 'lucide-react'
import { toast } from 'sonner'
import PredictionBadge from '../components/PredictionBadge'
import { predictionApi } from '../services/api'
import { extractApiError, formatPercent, triggerBlobDownload } from '../utils/formatters'

const CSV_TEMPLATE =
  'patient_reference,Age,Gender,Family_History,Hemoglobin,Fetal_Hemoglobin,RDW_CV,Serum_Ferritin,BRCA1_Expression,p53_Mutation,Sweat_Chloride,Sickled_RBC_Percent,IL6_Level\n' +
  'PT-BATCH-01,48,1,1,7.44,13.14,13.67,53.63,0.36,0,45.37,0.62,6.09\n' +
  'PT-BATCH-02,41,0,1,12.02,1.76,14.28,134.63,0.79,1,40.51,1.24,18.62\n'

export default function BatchPredictPage() {
  const [file, setFile] = useState(null)
  const [saveRecords, setSaveRecords] = useState(true)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)

  const handleFileChange = (e) => {
    const selected = e.target.files?.[0]
    if (!selected) return
    const lower = selected.name.toLowerCase()
    if (!lower.endsWith('.csv') && !lower.endsWith('.xlsx')) {
      toast.error('Please upload a .csv or .xlsx file.')
      return
    }
    setFile(selected)
  }

  const handleDownloadTemplate = () => {
    const blob = new Blob([CSV_TEMPLATE], { type: 'text/csv;charset=utf-8;' })
    triggerBlobDownload(blob, 'agdpm_batch_template.csv')
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!file) {
      toast.error('Please select a CSV or Excel file first.')
      return
    }
    setLoading(true)
    try {
      const formData = new FormData()
      formData.append('file', file)
      const { data } = await predictionApi.predictBatch(formData, saveRecords)
      setResult(data)
      toast.success(`Processed ${data.valid_rows} valid row(s)`)
    } catch (err) {
      toast.error(extractApiError(err, 'Batch inference failed'))
    } finally {
      setLoading(false)
    }
  }

  const handleExportCsv = () => {
    if (!result?.predictions?.length) return
    const headers = [
      'row_number',
      'patient_reference',
      'genetic_disorder_classification',
      'classification_confidence',
      'predicted_disease',
      'disease_confidence',
      'low_confidence',
      'prob_multifactorial',
      'prob_single_gene',
      'disease_probabilities',
    ]
    const rows = result.predictions.map((item) => [
      item.row_number,
      item.patient_reference,
      `"${item.genetic_disorder_classification || item.predicted_disorder}"`,
      item.classification_confidence ?? item.confidence_score,
      `"${item.predicted_disease || ''}"`,
      item.disease_confidence ?? '',
      item.low_confidence,
      item.class_probabilities?.['Multifactorial genetic disorder'] ?? '',
      item.class_probabilities?.['Single gene inherited disease'] ?? '',
      `"${JSON.stringify(item.disease_probabilities || {}).replace(/"/g, '""')}"`,
    ])
    const csvText = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n')
    const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' })
    triggerBlobDownload(blob, 'agdpm_batch_predictions.csv')
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-[#102A43]">Batch Prediction</h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Upload a CSV or Excel (.xlsx) dataset containing the 12 required patient features.
          </p>
        </div>
        <button
          type="button"
          onClick={handleDownloadTemplate}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-[#102A43]"
        >
          <Download className="w-4 h-4 text-[#0D9488]" />
          Download CSV Template
        </button>
      </div>

      {/* Upload Card */}
      <form
        onSubmit={handleSubmit}
        className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm space-y-5"
      >
        <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-300 hover:border-[#0D9488] rounded-2xl p-8 cursor-pointer bg-[#F8FAFC] transition-colors">
          <UploadCloud className="w-10 h-10 text-[#0D9488] mb-3" />
          <span className="text-sm font-semibold text-[#102A43]">
            {file ? file.name : 'Click to choose a .csv or .xlsx file'}
          </span>
          <span className="text-xs text-slate-400 mt-1">
            Maximum file size: 5 MB · Required columns: Age, Gender, Family_History, Hemoglobin, Fetal_Hemoglobin, RDW_CV, Serum_Ferritin, BRCA1_Expression, p53_Mutation, Sweat_Chloride, Sickled_RBC_Percent, IL6_Level
          </span>
          <input type="file" accept=".csv,.xlsx" onChange={handleFileChange} className="hidden" />
        </label>

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <label className="inline-flex items-center gap-2 text-sm text-slate-600 cursor-pointer">
            <input
              type="checkbox"
              checked={saveRecords}
              onChange={(e) => setSaveRecords(e.target.checked)}
              className="rounded border-slate-300 text-[#0D9488] focus:ring-[#0D9488]"
            />
            Save valid predictions to Prediction History
          </label>

          <button
            type="submit"
            disabled={loading || !file}
            className="inline-flex items-center justify-center gap-2 px-6 py-2.5 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-sm font-semibold disabled:opacity-50"
          >
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Running Batch Inference...
              </>
            ) : (
              <>
                <FileSpreadsheet className="w-4 h-4" />
                Run Batch Prediction
              </>
            )}
          </button>
        </div>
      </form>

      {/* Results */}
      {result && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="bg-white rounded-2xl border border-slate-200 p-4">
              <p className="text-xs text-slate-400 uppercase font-semibold">Total Rows</p>
              <p className="text-2xl font-bold text-[#102A43] mt-1">{result.total_rows}</p>
            </div>
            <div className="bg-white rounded-2xl border border-slate-200 p-4">
              <p className="text-xs text-slate-400 uppercase font-semibold">Valid Predictions</p>
              <p className="text-2xl font-bold text-[#0D9488] mt-1">{result.valid_rows}</p>
            </div>
            <div className="bg-white rounded-2xl border border-slate-200 p-4">
              <p className="text-xs text-slate-400 uppercase font-semibold">Invalid Rows</p>
              <p className="text-2xl font-bold text-rose-600 mt-1">{result.invalid_rows}</p>
            </div>
          </div>

          {result.errors?.length > 0 && (
            <div className="bg-rose-50 border border-rose-200 rounded-2xl p-5 space-y-2">
              <div className="flex items-center gap-2 text-rose-800 font-semibold text-sm">
                <AlertTriangle className="w-4 h-4" />
                Row Validation Errors ({result.errors.length})
              </div>
              <ul className="text-xs text-rose-700 space-y-1 max-h-44 overflow-y-auto">
                {result.errors.map((err) => (
                  <li key={err.row_number}>
                    <strong>Row {err.row_number}:</strong> {err.error}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {result.predictions?.length > 0 && (
            <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between">
                <div>
                  <h3 className="text-base font-bold text-[#102A43]">Batch Inference Results</h3>
                  <p className="text-xs text-slate-400">
                    Model: {result.model_name} (v{result.model_version})
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleExportCsv}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#102A43] hover:bg-[#0B1E30] text-white text-xs font-semibold"
                >
                  <Download className="w-4 h-4" />
                  Download Predictions CSV
                </button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="bg-slate-50 text-xs uppercase text-slate-500">
                    <tr>
                      <th className="px-6 py-3">Row</th>
                      <th className="px-6 py-3">Patient Ref</th>
                      <th className="px-6 py-3">Genetic Classification</th>
                      <th className="px-6 py-3">Class Conf.</th>
                      <th className="px-6 py-3">Predicted Disease</th>
                      <th className="px-6 py-3">Disease Conf.</th>
                      <th className="px-6 py-3">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {result.predictions.map((item) => (
                      <tr key={`${item.row_number}-${item.patient_reference}`} className="hover:bg-slate-50/60">
                        <td className="px-6 py-3 text-slate-500">{item.row_number}</td>
                        <td className="px-6 py-3 font-semibold text-[#102A43]">{item.patient_reference}</td>
                        <td className="px-6 py-3">
                          <PredictionBadge disorder={item.genetic_disorder_classification || item.predicted_disorder} />
                        </td>
                        <td className="px-6 py-3 font-medium">
                          {formatPercent(item.classification_confidence ?? item.confidence_score, 2)}
                        </td>
                        <td className="px-6 py-3 font-semibold text-[#0F766E]">
                          {item.predicted_disease || '—'}
                        </td>
                        <td className="px-6 py-3 font-medium">
                          {item.disease_confidence !== null && item.disease_confidence !== undefined
                            ? formatPercent(item.disease_confidence, 2)
                            : '—'}
                        </td>
                        <td className="px-6 py-3 text-xs">
                          {item.low_confidence ? (
                            <span className="text-amber-600 font-semibold">Below 80% threshold</span>
                          ) : (
                            <span className="text-[#0D9488] font-semibold">High confidence</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
