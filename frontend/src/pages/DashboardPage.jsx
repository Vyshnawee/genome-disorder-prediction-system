import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Activity, Award, FileCheck2, PlusCircle, Users } from 'lucide-react'
import { toast } from 'sonner'
import LoadingSpinner from '../components/LoadingSpinner'
import PredictionBadge from '../components/PredictionBadge'
import StatCard from '../components/StatCard'
import { dashboardApi } from '../services/api'
import { extractApiError, formatDateTime, formatPercent } from '../utils/formatters'

const PIE_COLORS = ['#0D9488', '#102A43']

export default function DashboardPage() {
  const [stats, setStats] = useState(null)
  const [charts, setCharts] = useState(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    Promise.all([dashboardApi.getStats(), dashboardApi.getCharts()])
      .then(([statsRes, chartsRes]) => {
        setStats(statsRes.data)
        setCharts(chartsRes.data)
      })
      .catch((err) => {
        toast.error(extractApiError(err, 'Failed to load dashboard data'))
      })
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return <LoadingSpinner label="Loading clinical analytics dashboard..." />
  }

  const singleGeneCount = stats?.predictions_by_category?.['Single gene inherited disease'] ?? 0
  const multifactorialCount = stats?.predictions_by_category?.['Multifactorial genetic disorder'] ?? 0

  return (
    <div className="space-y-6">
      {/* Header + Quick Predict */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-[#102A43]">Clinical Overview</h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Live prediction analytics and validated model accuracy ({stats?.best_model_name} v{stats?.model_version})
          </p>
        </div>
        <Link
          to="/predict"
          className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white font-semibold text-sm shadow-sm transition-colors"
        >
          <PlusCircle className="w-4 h-4" />
          Quick Predict
        </Link>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        <StatCard
          title="Total Patient Records"
          value={stats?.total_patients ?? 0}
          subtitle="Scoped to your account"
          icon={Users}
          accent="navy"
        />
        <StatCard
          title="Total Predictions"
          value={stats?.total_predictions ?? 0}
          subtitle={`${singleGeneCount} single-gene · ${multifactorialCount} multifactorial`}
          icon={Activity}
          accent="teal"
        />
        <StatCard
          title="Validated Model Accuracy"
          value={formatPercent(stats?.best_model_accuracy, 2)}
          subtitle={stats?.best_model_name}
          icon={Award}
          accent="sky"
        />
        <StatCard
          title="Macro F1 Score"
          value={formatPercent(stats?.best_model_macro_f1, 2)}
          subtitle="Held-out stratified test set"
          icon={FileCheck2}
          accent="teal"
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
          <h3 className="text-base font-bold text-[#102A43] mb-1">Prediction Distribution</h3>
          <p className="text-xs text-slate-400 mb-4">Breakdown by genetic disorder category</p>
          {stats?.total_predictions === 0 ? (
            <div className="h-64 flex items-center justify-center text-sm text-slate-400">
              Run your first prediction to populate category distribution.
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={charts?.category_distribution || []}
                    dataKey="count"
                    nameKey="category"
                    cx="50%"
                    cy="50%"
                    outerRadius={85}
                    innerRadius={48}
                    paddingAngle={4}
                  >
                    {(charts?.category_distribution || []).map((entry, idx) => (
                      <Cell key={entry.category} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
          <div className="flex flex-wrap justify-center gap-4 text-xs mt-2">
            {(charts?.category_distribution || []).map((entry, idx) => (
              <div key={entry.category} className="flex items-center gap-2">
                <span
                  className="w-3 h-3 rounded-full"
                  style={{ backgroundColor: PIE_COLORS[idx % PIE_COLORS.length] }}
                />
                <span className="font-medium text-slate-600">
                  {entry.category}: <strong>{entry.count}</strong>
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
          <h3 className="text-base font-bold text-[#102A43] mb-1">Monthly Prediction Activity</h3>
          <p className="text-xs text-slate-400 mb-4">Predictions recorded per calendar month</p>
          {(charts?.monthly_activity || []).length === 0 ? (
            <div className="h-64 flex items-center justify-center text-sm text-slate-400">
              No monthly activity recorded yet.
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={charts?.monthly_activity || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="month" tick={{ fontSize: 12, fill: '#64748B' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#64748B' }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#0D9488" radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Recent Predictions */}
      <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200/80 flex items-center justify-between">
          <div>
            <h3 className="text-base font-bold text-[#102A43]">Recent Predictions</h3>
            <p className="text-xs text-slate-400">Latest 5 statistical assessments saved in database</p>
          </div>
          <Link to="/history" className="text-xs font-semibold text-[#0D9488] hover:underline">
            View All History
          </Link>
        </div>

        {(stats?.recent_predictions || []).length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-500">
            No predictions recorded yet.{' '}
            <Link to="/predict" className="text-[#0D9488] font-semibold hover:underline">
              Create your first prediction
            </Link>
            .
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-6 py-3">Patient Ref</th>
                  <th className="px-6 py-3">Predicted Disorder</th>
                  <th className="px-6 py-3">Predicted Disease</th>
                  <th className="px-6 py-3">Confidence</th>
                  <th className="px-6 py-3">Date</th>
                  <th className="px-6 py-3 text-right">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {stats.recent_predictions.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50/70">
                    <td className="px-6 py-3.5 font-semibold text-[#102A43]">
                      {item.patient_reference}
                    </td>
                    <td className="px-6 py-3.5">
                      <PredictionBadge disorder={item.predicted_disorder} />
                    </td>
                    <td className="px-6 py-3.5 font-semibold text-[#0F766E]">
                      {item.predicted_disease || '—'}
                    </td>
                    <td className="px-6 py-3.5 font-medium">
                      {formatPercent(item.confidence_score, 1)}
                    </td>
                    <td className="px-6 py-3.5 text-slate-500">{formatDateTime(item.created_at)}</td>
                    <td className="px-6 py-3.5 text-right">
                      <Link
                        to={`/results/${item.id}`}
                        className="text-xs font-semibold text-[#0D9488] hover:underline"
                      >
                        Open Report
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
