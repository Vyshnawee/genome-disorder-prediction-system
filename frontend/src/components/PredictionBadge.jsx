export default function PredictionBadge({ disorder }) {
  const isSingleGene = disorder === 'Single gene inherited disease'
  return (
    <span
      className={`inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold ${
        isSingleGene
          ? 'bg-sky-50 text-[#102A43] border border-sky-200'
          : 'bg-teal-50 text-[#0F766E] border border-teal-200'
      }`}
    >
      {disorder}
    </span>
  )
}
