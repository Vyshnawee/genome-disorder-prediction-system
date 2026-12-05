import { motion } from 'framer-motion'

export default function StatCard({ title, value, subtitle, icon: Icon, accent = 'teal' }) {
  const accentStyles = {
    teal: 'bg-teal-50 text-[#0D9488]',
    navy: 'bg-slate-100 text-[#102A43]',
    sky: 'bg-sky-50 text-[#0284C7]',
    amber: 'bg-amber-50 text-amber-600',
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="bg-white rounded-2xl border border-slate-200/80 p-5 shadow-sm hover:shadow-md transition-shadow"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">{title}</p>
          <p className="text-2xl font-bold text-[#102A43] mt-1.5">{value}</p>
          {subtitle && <p className="text-xs text-slate-500 mt-1">{subtitle}</p>}
        </div>
        {Icon && (
          <div className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 ${accentStyles[accent]}`}>
            <Icon className="w-5 h-5" />
          </div>
        )}
      </div>
    </motion.div>
  )
}
