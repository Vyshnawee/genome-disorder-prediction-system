import { Loader2 } from 'lucide-react'

export default function LoadingSpinner({ label = 'Loading...' }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2.5 py-8 text-slate-500">
      <Loader2 className="w-7 h-7 animate-spin text-[#0D9488]" />
      <span className="text-sm font-medium">{label}</span>
    </div>
  )
}
