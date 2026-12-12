import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { ArrowDownRight, ArrowUpRight, Sparkles } from 'lucide-react'

const BINARY_VALUE_LABELS = {
  Gender: { 0: 'Female', 1: 'Male' },
  Family_History: { 0: 'No', 1: 'Yes' },
  p53_Mutation: { 0: 'Absent', 1: 'Present' },
}

function formatInputValue(feature, rawValue) {
  const map = BINARY_VALUE_LABELS[feature]
  if (map && (rawValue === 0 || rawValue === 1 || rawValue === '0' || rawValue === '1')) {
    return map[Number(rawValue)]
  }
  return String(rawValue)
}

export default function ShapExplanationCard({ explanation, accent = 'navy' }) {
  if (!explanation || !explanation.features?.length) return null

  const topFeatures = explanation.features.slice(0, 10)
  const chartData = topFeatures.map((item) => ({
    name: `${item.label} (${formatInputValue(item.feature, item.raw_value)})`,
    shapValue: Number(item.shap_value),
    direction: item.direction,
  }))

  const unitLabel = explanation.unit === 'log_odds' ? 'log-odds' : 'probability'

  return (
    <div className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-100 pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles className={`w-4 h-4 ${accent === 'teal' ? 'text-[#0D9488]' : 'text-[#102A43]'}`} />
            <h3 className="text-base font-bold text-[#102A43]">{explanation.stage}</h3>
          </div>
          <p className="text-xs text-slate-500 mt-1">
            Explaining predicted class:{' '}
            <strong className="text-[#102A43]">{explanation.explained_class}</strong> · Baseline ({unitLabel}):{' '}
            <span className="font-mono">{Number(explanation.base_value).toFixed(4)}</span>
          </p>
        </div>

        <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-semibold bg-slate-100 text-[#102A43] border border-slate-200 self-start">
          SHAP {explanation.explainer_type} · {explanation.model_name}
        </span>
      </div>

      {/* Positive vs Negative Legend */}
      <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-xs bg-[#0D9488]" />
          Positive (+) increases likelihood for <strong>{explanation.explained_class}</strong>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-xs bg-rose-600" />
          Negative (−) decreases likelihood for <strong>{explanation.explained_class}</strong>
        </span>
      </div>

      {/* Diverging Horizontal Bar Chart */}
      <div className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} layout="vertical" margin={{ left: 10, right: 24 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
            <XAxis type="number" tick={{ fontSize: 11 }} />
            <YAxis type="category" dataKey="name" width={175} tick={{ fontSize: 11 }} />
            <ReferenceLine x={0} stroke="#64748B" strokeWidth={1.5} />
            <Tooltip
              formatter={(val) => [`${Number(val) >= 0 ? '+' : ''}${Number(val).toFixed(4)} (${unitLabel})`, 'SHAP']}
            />
            <Bar dataKey="shapValue" radius={[4, 4, 4, 4]}>
              {chartData.map((entry) => (
                <Cell
                  key={entry.name}
                  fill={entry.shapValue >= 0 ? '#0D9488' : '#E11D48'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Top Feature Contributions Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="bg-slate-50 uppercase text-slate-500">
            <tr>
              <th className="px-3 py-2">Feature</th>
              <th className="px-3 py-2">Patient Input</th>
              <th className="px-3 py-2">SHAP Contribution</th>
              <th className="px-3 py-2">Impact Direction</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {explanation.features.slice(0, 6).map((item) => {
              const isPos = item.shap_value >= 0
              return (
                <tr key={item.feature} className="hover:bg-slate-50/70">
                  <td className="px-3 py-2 font-semibold text-[#102A43]">{item.label}</td>
                  <td className="px-3 py-2 font-mono text-slate-600">
                    {formatInputValue(item.feature, item.raw_value)}
                  </td>
                  <td
                    className={`px-3 py-2 font-mono font-bold ${
                      isPos ? 'text-[#0F766E]' : 'text-rose-600'
                    }`}
                  >
                    {isPos ? '+' : ''}
                    {Number(item.shap_value).toFixed(4)}
                  </td>
                  <td className="px-3 py-2">
                    <span
                      className={`inline-flex items-center gap-1 font-medium ${
                        isPos ? 'text-[#0F766E]' : 'text-rose-600'
                      }`}
                    >
                      {isPos ? (
                        <>
                          <ArrowUpRight className="w-3.5 h-3.5" /> Increases likelihood
                        </>
                      ) : (
                        <>
                          <ArrowDownRight className="w-3.5 h-3.5" /> Decreases likelihood
                        </>
                      )}
                    </span>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
