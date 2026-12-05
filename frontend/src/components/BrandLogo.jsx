import { Dna } from 'lucide-react'

export default function BrandLogo({ dark = false, collapsed = false }) {
  return (
    <div className="flex items-center gap-2.5 select-none">
      <div className="w-9 h-9 rounded-xl bg-[#0D9488] flex items-center justify-center shadow-sm shrink-0">
        <Dna className="w-5 h-5 text-white" />
      </div>
      {!collapsed && (
        <div className="leading-tight">
          <div className={`font-bold tracking-tight text-base ${dark ? 'text-white' : 'text-[#102A43]'}`}>
            AGDPM
          </div>
          <div className={`text-[11px] font-medium ${dark ? 'text-slate-300' : 'text-slate-500'}`}>
            Genetic Analytics
          </div>
        </div>
      )}
    </div>
  )
}
