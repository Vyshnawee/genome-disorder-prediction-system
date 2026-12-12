import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Award, Calendar, Database, GitBranch } from 'lucide-react'
import { toast } from 'sonner'
import LoadingSpinner from '../components/LoadingSpinner'
import StatCard from '../components/StatCard'
import { modelApi } from '../services/api'
import { extractApiError, formatDateTime, formatPercent } from '../utils/formatters'

export default function ModelPerformancePage() {
  const [metricsData, setMetricsData] = useState(null)
  const [stage, setStage] = useState('stage1')
  const [selectedModelName, setSelectedModelName] = useState('')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    modelApi
      .getMetrics()
      .then(({ data }) => {
        setMetricsData(data)
        setSelectedModelName(data.best_model.model_name)
      })
      .catch((err) => toast.error(extractApiError(err, 'Failed to load model metrics')))
      .finally(() => setLoading(false))
  }, [])

  const handleStageChange = (nextStage) => {
    setStage(nextStage)
    if (!metricsData) return
    if (nextStage === 'stage2' && metricsData.disease_best_model) {
      setSelectedModelName(metricsData.disease_best_model.model_name)
    } else {
      setSelectedModelName(metricsData.best_model.model_name)
    }
  }

  if (loading) {
    return <LoadingSpinner label="Loading evaluated model metrics..." />
  }

  if (!metricsData) return null

  const isStage2 = stage === 'stage2' && Boolean(metricsData.disease_best_model)
  const best = isStage2 ? metricsData.disease_best_model : metricsData.best_model
  const models = isStage2 ? metricsData.disease_models || [] : metricsData.models
  const trainingDate = isStage2
    ? metricsData.disease_training_date || metricsData.training_date
    : metricsData.training_date
  const datasetSize = isStage2
    ? metricsData.disease_dataset_size || 795
    : metricsData.dataset_size
  const classLabels = isStage2
    ? metricsData.disease_classes || [
        'Cystic Fibrosis',
        'Hemophilia',
        'Sickle Cell Anemia',
        'Thalassemia',
      ]
    : ['Multifactorial genetic disorder', 'Single gene inherited disease']

  const inspectedModel = models.find((m) => m.model_name === selectedModelName) || best

  const chartData = models.map((m) => ({
    name: m.model_name.replace('Artificial Neural Network (ANN)', 'Keras ANN'),
    Accuracy: Number((m.accuracy * 100).toFixed(2)),
    Precision: Number((m.precision * 100).toFixed(2)),
    Recall: Number((m.recall * 100).toFixed(2)),
    'Macro F1': Number((m.macro_f1 * 100).toFixed(2)),
  }))

  const cm = inspectedModel.confusion_matrix || []
  const hierarchical = metricsData.hierarchical_evaluation
  const stageGlobalShap = isStage2
    ? metricsData.global_shap_importance?.stage2
    : metricsData.global_shap_importance?.stage1
  const globalShapChartData = (stageGlobalShap?.features || []).map((f) => ({
    name: f.label,
    importance: f.importance_percent,
    meanAbsShap: f.mean_abs_shap,
  }))

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-[#102A43]">Model Performance &amp; Evaluation</h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Real held-out stratified test metrics across Stage 1 classification and Stage 2 specific disease prediction.
          </p>
        </div>

        {metricsData.disease_best_model && (
          <div className="inline-flex rounded-xl bg-white border border-slate-200 p-1 shadow-xs">
            <button
              type="button"
              onClick={() => handleStageChange('stage1')}
              className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
                !isStage2 ? 'bg-[#102A43] text-white' : 'text-slate-600 hover:bg-slate-50'
              }`}
            >
              Stage 1: Genetic Class
            </button>
            <button
              type="button"
              onClick={() => handleStageChange('stage2')}
              className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
                isStage2 ? 'bg-[#0D9488] text-white' : 'text-slate-600 hover:bg-slate-50'
              }`}
            >
              Stage 2: Specific Disease
            </button>
          </div>
        )}
      </div>

      {/* Best Model Summary + End-to-End Hierarchical Banner */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        <StatCard
          title={isStage2 ? 'Stage 2 Best Model' : 'Stage 1 Best Model'}
          value={best.model_name}
          subtitle={`Accuracy ${formatPercent(best.accuracy, 2)} · Macro F1 ${formatPercent(best.macro_f1, 2)}`}
          icon={Award}
          accent="teal"
        />
        <StatCard
          title="Training Timestamp"
          value={formatDateTime(trainingDate)}
          subtitle={`Model version v${metricsData.model_version}`}
          icon={Calendar}
          accent="navy"
        />
        <StatCard
          title={isStage2 ? 'Single-Gene Cohort' : 'Dataset Cohort Size'}
          value={`${datasetSize} Records`}
          subtitle={
            isStage2
              ? `${metricsData.disease_train_size} Train / ${metricsData.disease_test_size} Test (4 diseases)`
              : '80% Train (5-fold CV) / 20% Test'
          }
          icon={Database}
          accent="sky"
        />
        {hierarchical && (
          <StatCard
            title="Hierarchical End-to-End"
            value={formatPercent(hierarchical.end_to_end_accuracy, 2)}
            subtitle={`Macro F1 ${formatPercent(hierarchical.end_to_end_macro_f1, 2)} (n=${hierarchical.held_out_test_size})`}
            icon={GitBranch}
            accent="teal"
          />
        )}
      </div>

      {/* Charts: Accuracy/F1 and Precision/Recall */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
          <h3 className="text-base font-bold text-[#102A43] mb-1">Accuracy &amp; Macro F1 Comparison</h3>
          <p className="text-xs text-slate-400 mb-4">Percentage scores on stratified test split</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} angle={-15} textAnchor="end" height={55} />
                <YAxis domain={[80, 100]} unit="%" tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val) => `${val}%`} />
                <Legend />
                <Bar dataKey="Accuracy" fill="#102A43" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Macro F1" fill="#0D9488" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
          <h3 className="text-base font-bold text-[#102A43] mb-1">Precision &amp; Recall Comparison</h3>
          <p className="text-xs text-slate-400 mb-4">Weighted precision and recall across all models</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} angle={-15} textAnchor="end" height={55} />
                <YAxis domain={[80, 100]} unit="%" tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val) => `${val}%`} />
                <Legend />
                <Bar dataKey="Precision" fill="#38BDF8" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Recall" fill="#0F766E" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Model Comparison Table */}
      <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200">
          <h3 className="text-base font-bold text-[#102A43]">
            {isStage2 ? 'Stage 2 Disease Model Evaluation Table' : 'Stage 1 Classification Evaluation Table'}
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50 text-xs uppercase text-slate-500">
              <tr>
                <th className="px-5 py-3">Model</th>
                <th className="px-5 py-3">Framework</th>
                <th className="px-5 py-3">Accuracy</th>
                <th className="px-5 py-3">Precision</th>
                <th className="px-5 py-3">Recall</th>
                <th className="px-5 py-3">Weighted F1</th>
                <th className="px-5 py-3">Macro F1</th>
                <th className="px-5 py-3">ROC-AUC</th>
                <th className="px-5 py-3">5-Fold CV F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {models.map((m) => {
                const isBest = m.model_name === best.model_name
                return (
                  <tr
                    key={m.model_name}
                    onClick={() => setSelectedModelName(m.model_name)}
                    className={`cursor-pointer transition-colors ${
                      m.model_name === inspectedModel.model_name
                        ? 'bg-teal-50/60'
                        : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="px-5 py-3.5 font-semibold text-[#102A43]">
                      {m.model_name}
                      {isBest && (
                        <span className="ml-2 px-2 py-0.5 rounded-full text-[10px] bg-[#0D9488] text-white">
                          BEST
                        </span>
                      )}
                    </td>
                    <td className="px-5 py-3.5 text-xs text-slate-500">{m.framework}</td>
                    <td className="px-5 py-3.5">{formatPercent(m.accuracy, 2)}</td>
                    <td className="px-5 py-3.5">{formatPercent(m.precision, 2)}</td>
                    <td className="px-5 py-3.5">{formatPercent(m.recall, 2)}</td>
                    <td className="px-5 py-3.5">{formatPercent(m.weighted_f1, 2)}</td>
                    <td className="px-5 py-3.5 font-bold text-[#0D9488]">{formatPercent(m.macro_f1, 2)}</td>
                    <td className="px-5 py-3.5">{formatPercent(m.roc_auc, 2)}</td>
                    <td className="px-5 py-3.5">{formatPercent(m.cv_macro_f1, 2)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confusion Matrix & Classification Report */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-base font-bold text-[#102A43]">Confusion Matrix</h3>
              <p className="text-xs text-slate-400">Viewing: {inspectedModel.model_name}</p>
            </div>
            <select
              value={selectedModelName}
              onChange={(e) => setSelectedModelName(e.target.value)}
              className="px-3 py-1.5 rounded-xl border border-slate-300 text-xs font-medium bg-white"
            >
              {models.map((m) => (
                <option key={m.model_name} value={m.model_name}>
                  {m.model_name}
                </option>
              ))}
            </select>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-center border-collapse text-xs">
              <thead>
                <tr>
                  <th className="p-2" />
                  {classLabels.map((lbl) => (
                    <th key={lbl} className="p-2 font-semibold text-slate-500">
                      Pred: {lbl.replace(' genetic disorder', '').replace(' inherited disease', '')}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {classLabels.map((rowLbl, rIdx) => (
                  <tr key={rowLbl}>
                    <td className="p-2 font-semibold text-slate-500 text-right">
                      Actual: {rowLbl.replace(' genetic disorder', '').replace(' inherited disease', '')}
                    </td>
                    {classLabels.map((_, cIdx) => (
                      <td
                        key={`${rIdx}-${cIdx}`}
                        className={`p-3 border border-slate-200 font-bold text-base ${
                          rIdx === cIdx
                            ? 'bg-teal-50 text-[#0F766E]'
                            : 'bg-rose-50/50 text-rose-700 font-semibold'
                        }`}
                      >
                        {cm[rIdx]?.[cIdx] ?? 0}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
          <h3 className="text-base font-bold text-[#102A43] mb-1">Classification Report</h3>
          <p className="text-xs text-slate-400 mb-4">Per-class precision, recall, F1, and support</p>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Class / Average</th>
                  <th className="px-4 py-2.5">Precision</th>
                  <th className="px-4 py-2.5">Recall</th>
                  <th className="px-4 py-2.5">F1-Score</th>
                  <th className="px-4 py-2.5">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {[...classLabels, 'macro avg', 'weighted avg'].map((key) => {
                  const row = inspectedModel.classification_report?.[key]
                  if (!row) return null
                  return (
                    <tr key={key}>
                      <td className="px-4 py-2.5 font-semibold text-[#102A43]">{key}</td>
                      <td className="px-4 py-2.5">{Number(row.precision).toFixed(4)}</td>
                      <td className="px-4 py-2.5">{Number(row.recall).toFixed(4)}</td>
                      <td className="px-4 py-2.5">{Number(row['f1-score']).toFixed(4)}</td>
                      <td className="px-4 py-2.5">{row.support}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Global SHAP Feature Importance */}
      {stageGlobalShap && globalShapChartData.length > 0 && (
        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div>
              <h3 className="text-base font-bold text-[#102A43]">
                Global SHAP Feature Importance ({isStage2 ? 'Stage 2 Specific Disease' : 'Stage 1 Genetic Classification'})
              </h3>
              <p className="text-xs text-slate-400">
                Mean |SHAP| share (%) computed via {stageGlobalShap.explainer_type} on {stageGlobalShap.sample_size} preprocessed training background samples
              </p>
            </div>
            <span className="px-3 py-1 rounded-full text-xs font-semibold bg-teal-50 text-[#0F766E] border border-teal-200 self-start">
              {stageGlobalShap.explainer_type}
            </span>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={globalShapChartData} layout="vertical" margin={{ left: 10, right: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" unit="%" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={150} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val) => [`${val}%`, 'Mean |SHAP| Share']} />
                <Bar dataKey="importance" fill={isStage2 ? '#0D9488' : '#102A43'} radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  )
}
