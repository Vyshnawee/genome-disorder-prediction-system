import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import { toast } from 'sonner'
import { Activity, AlertCircle, Loader2, RotateCcw, Sparkles } from 'lucide-react'
import LoadingSpinner from '../components/LoadingSpinner'
import { useModelFeatures } from '../hooks/useModelFeatures'
import { predictionApi } from '../services/api'
import { extractApiError } from '../utils/formatters'

const predictionSchema = z.object({
  patient_reference: z.string().max(64).optional().or(z.literal('')),
  Age: z.coerce.number().int('Age must be an integer').min(0).max(120),
  Gender: z.coerce.number().int().refine((v) => v === 0 || v === 1, 'Select 0 or 1'),
  Family_History: z.coerce.number().int().refine((v) => v === 0 || v === 1, 'Select 0 or 1'),
  Hemoglobin: z.coerce.number().finite().min(0).max(30),
  Fetal_Hemoglobin: z.coerce.number().finite().min(-10).max(100),
  RDW_CV: z.coerce.number().finite().min(0).max(50),
  Serum_Ferritin: z.coerce.number().finite().min(-50).max(2000),
  BRCA1_Expression: z.coerce.number().finite().min(-5).max(20),
  p53_Mutation: z.coerce.number().int().refine((v) => v === 0 || v === 1, 'Select 0 or 1'),
  IL6_Level: z.coerce.number().finite().min(-10).max(500),
  Sweat_Chloride: z.coerce.number().finite().min(0).max(200),
  Sickled_RBC_Percent: z.coerce.number().finite().min(-10).max(100),
})

const SECTION_ORDER = [
  'Patient Information',
  'Blood Test Results',
  'Genetic Markers',
  'Other Tests',
]

export default function PredictPage() {
  const { features, loading: schemaLoading, error: schemaError } = useModelFeatures()
  const [submitting, setSubmitting] = useState(false)
  const navigate = useNavigate()

  const {
    register,
    handleSubmit,
    reset,
    setValue,
    formState: { errors },
  } = useForm({
    resolver: zodResolver(predictionSchema),
    defaultValues: {
      patient_reference: '',
      Age: '',
      Gender: '0',
      Family_History: '0',
      Hemoglobin: '',
      Fetal_Hemoglobin: '',
      RDW_CV: '',
      Serum_Ferritin: '',
      BRCA1_Expression: '',
      p53_Mutation: '0',
      IL6_Level: '',
      Sweat_Chloride: '',
      Sickled_RBC_Percent: '',
    },
  })

  const fillSampleRecord = () => {
    setValue('patient_reference', 'PT-DEMO-01')
    setValue('Age', 41)
    setValue('Gender', '0')
    setValue('Family_History', '1')
    setValue('Hemoglobin', 12.02)
    setValue('Fetal_Hemoglobin', 1.76)
    setValue('RDW_CV', 14.28)
    setValue('Serum_Ferritin', 134.63)
    setValue('BRCA1_Expression', 0.79)
    setValue('p53_Mutation', '1')
    setValue('IL6_Level', 18.62)
    setValue('Sweat_Chloride', 40.51)
    setValue('Sickled_RBC_Percent', 1.24)
    toast.info('Populated sample record from dataset schema')
  }

  const onSubmit = async (values) => {
    setSubmitting(true)
    try {
      const payload = {
        ...values,
        patient_reference: values.patient_reference?.trim() || null,
      }
      const { data } = await predictionApi.predictSingle(payload)
      toast.success('Prediction completed')
      navigate(`/results/${data.id}`, { state: { prediction: data } })
    } catch (err) {
      toast.error(extractApiError(err, 'Prediction request failed'))
    } finally {
      setSubmitting(false)
    }
  }

  if (schemaLoading) {
    return <LoadingSpinner label="Loading dataset feature schema..." />
  }

  if (schemaError) {
    return (
      <div className="bg-rose-50 border border-rose-200 rounded-2xl p-6 text-rose-700 flex items-center gap-3">
        <AlertCircle className="w-5 h-5 shrink-0" />
        <span>{schemaError}</span>
      </div>
    )
  }

  const grouped = SECTION_ORDER.map((section) => ({
    section,
    fields: features.filter((f) => f.section === section),
  }))

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-[#102A43]">Genetic Disorder Prediction</h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Enter all 12 required patient and biomarker measurements matching the trained dataset schema.
          </p>
        </div>
        <button
          type="button"
          onClick={fillSampleRecord}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-[#102A43]"
        >
          <Sparkles className="w-3.5 h-3.5 text-[#0D9488]" />
          Load Sample Values
        </button>
      </div>

      <form onSubmit={handleSubmit(onSubmit)} className="space-y-6">
        <div className="bg-white rounded-2xl border border-slate-200/80 p-5 shadow-sm">
          <label className="block text-sm font-semibold text-[#102A43] mb-1">
            Patient Reference ID <span className="text-xs font-normal text-slate-400">(Optional, non-identifying)</span>
          </label>
          <input
            type="text"
            placeholder="e.g., PT-2026-0042 (auto-generated if left blank)"
            {...register('patient_reference')}
            className="w-full sm:max-w-md px-3.5 py-2.5 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
          />
        </div>

        {grouped.map(({ section, fields }, idx) => (
          <div key={section} className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm">
            <div className="flex items-center gap-2.5 mb-5 pb-3 border-b border-slate-100">
              <span className="w-7 h-7 rounded-lg bg-[#102A43] text-white text-xs font-bold flex items-center justify-center">
                {String.fromCharCode(65 + idx)}
              </span>
              <h3 className="text-base font-bold text-[#102A43]">Section {String.fromCharCode(65 + idx)}: {section}</h3>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              {fields.map((field) => (
                <div key={field.name}>
                  <div className="flex items-center justify-between mb-1">
                    <label htmlFor={field.name} className="text-sm font-semibold text-[#102A43]">
                      {field.label} <span className="text-rose-500">*</span>
                    </label>
                    <span className="text-[11px] font-mono text-slate-400">
                      Observed: {field.dataset_min} to {field.dataset_max}
                    </span>
                  </div>

                  {field.input_type === 'binary' ? (
                    <select
                      id={field.name}
                      {...register(field.name)}
                      className="w-full px-3.5 py-2.5 rounded-xl border border-slate-300 bg-white text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
                    >
                      <option value="0">0 — {field.name === 'Gender' ? 'Encoded 0' : 'Absent / Not Detected (0)'}</option>
                      <option value="1">1 — {field.name === 'Gender' ? 'Encoded 1' : 'Present / Detected (1)'}</option>
                    </select>
                  ) : (
                    <input
                      id={field.name}
                      type="number"
                      step={field.input_type === 'integer' ? '1' : 'any'}
                      placeholder={`Dataset median: ${field.dataset_median}`}
                      {...register(field.name)}
                      className="w-full px-3.5 py-2.5 rounded-xl border border-slate-300 text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
                    />
                  )}

                  <p className="text-xs text-slate-400 mt-1">{field.description}</p>
                  {errors[field.name] && (
                    <p className="text-xs text-rose-600 mt-1 font-medium">{errors[field.name].message}</p>
                  )}
                </div>
              ))}
            </div>
          </div>
        ))}

        <div className="flex flex-col sm:flex-row items-center justify-between gap-4 bg-white rounded-2xl border border-slate-200/80 p-5 shadow-sm">
          <p className="text-xs text-slate-500">
            Predictions use the serialized training preprocessor and validated classifier. Statistical output only.
          </p>
          <div className="flex items-center gap-3 w-full sm:w-auto justify-end">
            <button
              type="button"
              onClick={() => reset()}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl border border-slate-300 hover:bg-slate-50 text-sm font-semibold text-slate-700"
            >
              <RotateCcw className="w-4 h-4" />
              Reset Form
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 px-6 py-2.5 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-sm font-semibold shadow-sm disabled:opacity-60"
            >
              {submitting ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Running Prediction...
                </>
              ) : (
                <>
                  <Activity className="w-4 h-4" />
                  Predict Disorder
                </>
              )}
            </button>
          </div>
        </div>
      </form>
    </div>
  )
}
