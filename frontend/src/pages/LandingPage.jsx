import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  FileSpreadsheet,
  Lock,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import BrandLogo from '../components/BrandLogo'
import { modelApi } from '../services/api'
import { formatPercent } from '../utils/formatters'

export default function LandingPage() {
  const [modelInfo, setModelInfo] = useState(null)

  useEffect(() => {
    modelApi
      .getInfo()
      .then(({ data }) => setModelInfo(data))
      .catch(() => {})
  }, [])

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#334155]">
      {/* Top Bar */}
      <header className="bg-white/90 backdrop-blur border-b border-slate-200/80 sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
          <BrandLogo />
          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <a href="#features" className="hover:text-[#102A43]">Features</a>
            <a href="#workflow" className="hover:text-[#102A43]">How It Works</a>
            <a href="#technology" className="hover:text-[#102A43]">Technology</a>
          </nav>
          <div className="flex items-center gap-3">
            <Link
              to="/login"
              className="px-4 py-2 text-sm font-semibold text-[#102A43] hover:bg-slate-100 rounded-xl transition-colors"
            >
              Login
            </Link>
            <Link
              to="/register"
              className="px-4 py-2 text-sm font-semibold bg-[#0D9488] hover:bg-[#0F766E] text-white rounded-xl shadow-sm transition-colors"
            >
              Register
            </Link>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative overflow-hidden bg-gradient-to-br from-[#102A43] via-[#163656] to-[#0D9488] text-white">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-16 lg:py-24 grid lg:grid-cols-2 gap-12 items-center">
          <div>
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/10 border border-white/20 text-xs font-semibold text-[#38BDF8] mb-5">
              <Sparkles className="w-3.5 h-3.5" />
              Clinical Machine Learning &amp; Deep Learning Benchmark
            </div>
            <h1 className="text-3xl sm:text-4xl lg:text-5xl font-extrabold tracking-tight leading-tight">
              Advanced Genetic Disorder Prediction Model Empowered with Deep Learning (AGDPM)
            </h1>
            <p className="mt-5 text-slate-200 text-base sm:text-lg leading-relaxed max-w-2xl">
              Predict whether patient clinical indicators, hematology results, family history, and
              genetic markers align with a <span className="font-semibold text-white">Single gene inherited disease</span> or
              a <span className="font-semibold text-white">Multifactorial genetic disorder</span> using
              leakage-free, cross-validated ML &amp; ANN models.
            </p>
            <div className="mt-8 flex flex-wrap gap-4">
              <Link
                to="/register"
                className="inline-flex items-center gap-2 px-6 py-3.5 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white font-semibold shadow-lg transition-all"
              >
                Get Started
                <ArrowRight className="w-4 h-4" />
              </Link>
              <Link
                to="/login"
                className="inline-flex items-center gap-2 px-6 py-3.5 rounded-xl bg-white/10 hover:bg-white/20 text-white font-semibold border border-white/25 transition-all"
              >
                Clinician Login
              </Link>
            </div>
          </div>

          <div className="bg-white/10 backdrop-blur-md border border-white/20 rounded-2xl p-6 space-y-5">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase tracking-wider font-semibold text-sky-200">
                Validated Pipeline Status
              </span>
              <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-400/20 text-emerald-200 border border-emerald-300/30">
                Active Model Loaded
              </span>
            </div>
            <div className="grid grid-cols-2 gap-4">
              <div className="bg-white/10 rounded-xl p-4">
                <p className="text-xs text-slate-300">Selected Best Model</p>
                <p className="text-lg font-bold mt-1">
                  {modelInfo?.best_model_name || 'Trained Classifier'}
                </p>
              </div>
              <div className="bg-white/10 rounded-xl p-4">
                <p className="text-xs text-slate-300">Dataset Cohort</p>
                <p className="text-lg font-bold mt-1">
                  {modelInfo ? `${modelInfo.dataset_size} Records` : '1,000 Records'}
                </p>
              </div>
              <div className="bg-white/10 rounded-xl p-4">
                <p className="text-xs text-slate-300">Authorized Features</p>
                <p className="text-lg font-bold mt-1">12 Clinical &amp; Marker Inputs</p>
              </div>
              <div className="bg-white/10 rounded-xl p-4">
                <p className="text-xs text-slate-300">Confidence Guardrail</p>
                <p className="text-lg font-bold mt-1">
                  {modelInfo ? formatPercent(modelInfo.confidence_threshold, 0) : '80%'} Threshold
                </p>
              </div>
            </div>
            <p className="text-xs text-slate-200/90 leading-relaxed border-t border-white/15 pt-4">
              All outputs are statistical model predictions intended for analytical decision support,
              not confirmed medical diagnoses. Target-leakage columns are strictly excluded.
            </p>
          </div>
        </div>
      </section>

      {/* Key Features */}
      <section id="features" className="max-w-7xl mx-auto px-4 sm:px-6 py-16">
        <div className="text-center max-w-2xl mx-auto mb-12">
          <h2 className="text-2xl sm:text-3xl font-bold text-[#102A43]">Key System Capabilities</h2>
          <p className="text-slate-500 mt-2">
            Built for reproducible genetic classification, patient record auditing, and model transparency.
          </p>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-6">
          {[
            {
              icon: Activity,
              title: '12-Feature Clinical Inference',
              desc: 'Structured intake covering patient demographics, blood panel indices, genetic markers, and sweat/RBC tests.',
            },
            {
              icon: ShieldCheck,
              title: 'Leakage-Free Preprocessing',
              desc: 'Imputers and scalers are fitted exclusively on training folds; subclass labels are strictly excluded.',
            },
            {
              icon: FileSpreadsheet,
              title: 'Batch CSV & Excel Scoring',
              desc: 'Upload .csv or .xlsx cohorts with schema validation, row-level error reporting, and CSV export.',
            },
            {
              icon: BarChart3,
              title: '6-Model Performance Benchmark',
              desc: 'Compare Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, and Keras ANN.',
            },
            {
              icon: Lock,
              title: 'Authenticated Record Isolation',
              desc: 'Argon2 password hashing, JWT bearer security, and strict per-user ownership on patient predictions and PDF reports.',
            },
            {
              icon: Database,
              title: 'Audit History & PDF Reports',
              desc: 'Searchable prediction history with date/category filters and downloadable ReportLab PDF summaries.',
            },
          ].map(({ icon: Icon, title, desc }) => (
            <div
              key={title}
              className="bg-white rounded-2xl border border-slate-200/80 p-6 shadow-sm hover:shadow-md transition-shadow"
            >
              <div className="w-11 h-11 rounded-xl bg-teal-50 text-[#0D9488] flex items-center justify-center mb-4">
                <Icon className="w-5 h-5" />
              </div>
              <h3 className="text-base font-bold text-[#102A43]">{title}</h3>
              <p className="text-sm text-slate-500 mt-2 leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* How It Works */}
      <section id="workflow" className="bg-white border-y border-slate-200/80 py-16">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <div className="text-center max-w-2xl mx-auto mb-12">
            <h2 className="text-2xl sm:text-3xl font-bold text-[#102A43]">How the Prediction Process Works</h2>
            <p className="text-slate-500 mt-2">Four deterministic stages from clinical data entry to verified PDF report.</p>
          </div>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-6">
            {[
              { step: '01', title: 'Authenticate Clinician', desc: 'Sign in with JWT-secured credentials to isolate patient predictions.' },
              { step: '02', title: 'Enter 12 Clinical Inputs', desc: 'Provide patient info, blood tests, genetic markers, and clinical tests.' },
              { step: '03', title: 'Pipeline Inference', desc: 'Saved Joblib preprocessing transforms inputs identically to training.' },
              { step: '04', title: 'Confidence & PDF Export', desc: 'Review class probabilities, <80% caution alerts, and export a PDF report.' },
            ].map((item) => (
              <div key={item.step} className="rounded-2xl bg-[#F8FAFC] border border-slate-200 p-6">
                <span className="text-xs font-bold text-[#0D9488] tracking-widest">STEP {item.step}</span>
                <h3 className="text-base font-bold text-[#102A43] mt-2">{item.title}</h3>
                <p className="text-sm text-slate-500 mt-2">{item.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Technology Overview */}
      <section id="technology" className="max-w-7xl mx-auto px-4 sm:px-6 py-16">
        <div className="bg-[#102A43] text-white rounded-3xl p-8 sm:p-10 grid lg:grid-cols-2 gap-8 items-center">
          <div>
            <div className="flex items-center gap-2 text-[#38BDF8] text-sm font-semibold mb-2">
              <Cpu className="w-4 h-4" />
              Full-Stack Architecture
            </div>
            <h2 className="text-2xl sm:text-3xl font-bold">Built on Proven Scientific &amp; Web Engineering</h2>
            <p className="text-slate-300 mt-3 text-sm sm:text-base leading-relaxed">
              AGDPM pairs a Python FastAPI inference backend and SQLAlchemy/Alembic persistence layer
              with a responsive React + Tailwind CSS analytics frontend.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-3 text-sm">
            {[
              'React 18 + Vite + Tailwind CSS',
              'FastAPI + Pydantic v2',
              'Scikit-learn & XGBoost',
              'TensorFlow / Keras ANN',
              'SQLAlchemy + Alembic',
              'Argon2 + JWT Security',
            ].map((tech) => (
              <div key={tech} className="flex items-center gap-2 bg-white/10 rounded-xl px-3.5 py-2.5">
                <CheckCircle2 className="w-4 h-4 text-[#0D9488] shrink-0" />
                <span>{tech}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="bg-white border-t border-slate-200 py-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <p className="font-semibold text-[#102A43]">
            AGDPM — Advanced Genetic Disorder Prediction Model Empowered with Deep Learning
          </p>
          <p>Statistical prediction tool for research &amp; academic demonstration — not a medical diagnosis.</p>
        </div>
      </footer>
    </div>
  )
}
