import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ChevronLeft, ChevronRight, Download, Eye, Filter, Search } from 'lucide-react'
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

export default function HistoryPage() {
  const [items, setItems] = useState([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [totalPages, setTotalPages] = useState(1)
  const [loading, setLoading] = useState(true)

  const [search, setSearch] = useState('')
  const [category, setCategory] = useState('all')
  const [startDate, setStartDate] = useState('')
  const [endDate, setEndDate] = useState('')

  const fetchHistory = useCallback(async () => {
    setLoading(true)
    try {
      const params = { page, page_size: 10 }
      if (search.trim()) params.search = search.trim()
      if (category !== 'all') params.category = category
      if (startDate) params.start_date = startDate
      if (endDate) params.end_date = endDate

      const { data } = await predictionApi.list(params)
      setItems(data.items)
      setTotal(data.total)
      setTotalPages(data.total_pages)
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to fetch prediction history'))
    } finally {
      setLoading(false)
    }
  }, [page, search, category, startDate, endDate])

  useEffect(() => {
    fetchHistory()
  }, [fetchHistory])

  const handleDownload = async (item) => {
    try {
      const { data } = await predictionApi.downloadReport(item.id)
      triggerBlobDownload(data, `AGDPM_Report_${item.patient_reference}_${item.id}.pdf`)
      toast.success('PDF report downloaded')
    } catch (err) {
      toast.error(extractApiError(err, 'Download failed'))
    }
  }

  const handleResetFilters = () => {
    setSearch('')
    setCategory('all')
    setStartDate('')
    setEndDate('')
    setPage(1)
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-[#102A43]">Prediction History</h2>
        <p className="text-sm text-slate-500 mt-0.5">
          Search, filter, inspect, and export your authorized prediction records ({total} total).
        </p>
      </div>

      {/* Filters */}
      <div className="bg-white rounded-2xl border border-slate-200/80 p-5 shadow-sm grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4 items-end">
        <div>
          <label className="block text-xs font-semibold text-slate-500 mb-1">Search Ref / Disorder / Disease</label>
          <div className="relative">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value)
                setPage(1)
              }}
              placeholder="PT-... or disease"
              className="w-full pl-9 pr-3 py-2 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
            />
          </div>
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-500 mb-1">Predicted Category</label>
          <div className="relative">
            <Filter className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
            <select
              value={category}
              onChange={(e) => {
                setCategory(e.target.value)
                setPage(1)
              }}
              className="w-full pl-9 pr-3 py-2 rounded-xl border border-slate-300 bg-white text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
            >
              <option value="all">All Categories</option>
              <option value="Single gene inherited disease">Single gene inherited disease</option>
              <option value="Multifactorial genetic disorder">Multifactorial genetic disorder</option>
            </select>
          </div>
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-500 mb-1">From Date</label>
          <input
            type="date"
            value={startDate}
            onChange={(e) => {
              setStartDate(e.target.value)
              setPage(1)
            }}
            className="w-full px-3 py-2 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
          />
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-500 mb-1">To Date</label>
          <input
            type="date"
            value={endDate}
            onChange={(e) => {
              setEndDate(e.target.value)
              setPage(1)
            }}
            className="w-full px-3 py-2 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
          />
        </div>

        <button
          type="button"
          onClick={handleResetFilters}
          className="px-4 py-2 rounded-xl border border-slate-300 hover:bg-slate-50 text-xs font-semibold text-slate-700 h-[38px]"
        >
          Clear Filters
        </button>
      </div>

      {/* Table */}
      <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm overflow-hidden">
        {loading ? (
          <LoadingSpinner label="Loading prediction history..." />
        ) : items.length === 0 ? (
          <div className="p-10 text-center text-sm text-slate-500">
            No matching prediction records found.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-6 py-3.5">ID</th>
                  <th className="px-6 py-3.5">Patient Reference</th>
                  <th className="px-6 py-3.5">Predicted Category</th>
                  <th className="px-6 py-3.5">Predicted Disease</th>
                  <th className="px-6 py-3.5">Confidence</th>
                  <th className="px-6 py-3.5">Model</th>
                  <th className="px-6 py-3.5">Timestamp</th>
                  <th className="px-6 py-3.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {items.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50/70">
                    <td className="px-6 py-3.5 text-slate-500">#{item.id}</td>
                    <td className="px-6 py-3.5 font-semibold text-[#102A43]">
                      {item.patient_reference}
                    </td>
                    <td className="px-6 py-3.5">
                      <PredictionBadge disorder={item.predicted_disorder} />
                    </td>
                    <td className="px-6 py-3.5 font-semibold text-[#0F766E]">
                      {item.predicted_disease || '—'}
                    </td>
                    <td className="px-6 py-3.5">
                      <span
                        className={`font-semibold ${
                          item.low_confidence ? 'text-amber-600' : 'text-[#0D9488]'
                        }`}
                      >
                        {formatPercent(item.confidence_score, 1)}
                      </span>
                      {item.disease_confidence !== null && item.disease_confidence !== undefined && (
                        <span className="block text-[11px] text-slate-400">
                          Disease: {formatPercent(item.disease_confidence, 1)}
                        </span>
                      )}
                    </td>
                    <td className="px-6 py-3.5 text-xs text-slate-500">
                      {item.model_name} v{item.model_version}
                    </td>
                    <td className="px-6 py-3.5 text-slate-500">{formatDateTime(item.created_at)}</td>
                    <td className="px-6 py-3.5 text-right">
                      <div className="inline-flex items-center gap-2">
                        <Link
                          to={`/results/${item.id}`}
                          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-xs font-semibold text-[#102A43]"
                        >
                          <Eye className="w-3.5 h-3.5" />
                          View
                        </Link>
                        <button
                          type="button"
                          onClick={() => handleDownload(item)}
                          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-teal-50 hover:bg-teal-100 text-xs font-semibold text-[#0F766E]"
                        >
                          <Download className="w-3.5 h-3.5" />
                          PDF
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Pagination */}
        <div className="px-6 py-4 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
          <span>
            Page <strong>{page}</strong> of <strong>{totalPages}</strong>
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-slate-300 disabled:opacity-40 hover:bg-slate-50 font-semibold"
            >
              <ChevronLeft className="w-4 h-4" />
              Previous
            </button>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-slate-300 disabled:opacity-40 hover:bg-slate-50 font-semibold"
            >
              Next
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
