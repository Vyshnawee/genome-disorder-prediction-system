import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import ResultPage from '../pages/ResultPage'

vi.mock('../services/api', () => ({
  predictionApi: {
    getById: vi.fn(),
    downloadReport: vi.fn(),
  },
}))

// ResizeObserver mock for Recharts ResponsiveContainer in jsdom
globalThis.ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
}

describe('ResultPage hierarchical rendering', () => {
  it('displays genetic classification, predicted disease, and both confidence scores', () => {
    const samplePrediction = {
      id: 42,
      patient_id: 7,
      patient_reference: 'PT-HIER-42',
      predicted_disorder: 'Single gene inherited disease',
      genetic_disorder_classification: 'Single gene inherited disease',
      predicted_disease: 'Thalassemia',
      confidence_score: 0.94,
      classification_confidence: 0.94,
      disease_confidence: 0.89,
      confidence_threshold: 0.8,
      low_confidence: false,
      class_probabilities: {
        'Single gene inherited disease': 0.94,
        'Multifactorial genetic disorder': 0.06,
      },
      classification_probabilities: {
        'Single gene inherited disease': 0.94,
        'Multifactorial genetic disorder': 0.06,
      },
      disease_probabilities: {
        Thalassemia: 0.89,
        Hemophilia: 0.05,
        'Sickle Cell Anemia': 0.04,
        'Cystic Fibrosis': 0.02,
      },
      model_name: 'Logistic Regression',
      model_version: '1.0.0',
      disease_model_name: 'XGBoost',
      disease_model_version: '1.0.0',
      disease_prediction_basis: 'stage2_classifier',
      input_features: {
        Age: 48,
        Gender: 1,
        Family_History: 1,
        Hemoglobin: 7.44,
      },
      created_at: '2026-12-05T12:00:00Z',
    }

    render(
      <MemoryRouter initialEntries={[{ pathname: '/results/42', state: { prediction: samplePrediction } }]}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
        </Routes>
      </MemoryRouter>
    )

    expect(screen.getAllByText('Single gene inherited disease').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Thalassemia').length).toBeGreaterThan(0)
    expect(screen.getByText('94.00%')).toBeInTheDocument()
    expect(screen.getByText('89.00%')).toBeInTheDocument()
    expect(screen.getByText(/Genetic Classification Probability Distribution/i)).toBeInTheDocument()
    expect(screen.getByText(/Disease-Level Probability Distribution/i)).toBeInTheDocument()
    expect(screen.getByText(/Medical Disclaimer:/i)).toBeInTheDocument()
  })

  it('displays Multifactorial Breast Cancer fallback note without fabricating extra subclasses', () => {
    const mfPrediction = {
      id: 43,
      patient_id: 8,
      patient_reference: 'PT-HIER-43',
      predicted_disorder: 'Multifactorial genetic disorder',
      genetic_disorder_classification: 'Multifactorial genetic disorder',
      predicted_disease: 'Breast Cancer',
      confidence_score: 0.97,
      classification_confidence: 0.97,
      disease_confidence: 1.0,
      confidence_threshold: 0.8,
      low_confidence: false,
      class_probabilities: {
        'Multifactorial genetic disorder': 0.97,
        'Single gene inherited disease': 0.03,
      },
      classification_probabilities: {
        'Multifactorial genetic disorder': 0.97,
        'Single gene inherited disease': 0.03,
      },
      disease_probabilities: {
        'Breast Cancer': 1.0,
      },
      model_name: 'Logistic Regression',
      model_version: '1.0.0',
      disease_model_name: 'XGBoost',
      disease_model_version: '1.0.0',
      disease_prediction_basis: 'dataset_single_subclass',
      input_features: { Age: 41 },
      created_at: '2026-12-05T12:00:00Z',
    }

    render(
      <MemoryRouter initialEntries={[{ pathname: '/results/43', state: { prediction: mfPrediction } }]}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
        </Routes>
      </MemoryRouter>
    )

    expect(screen.getAllByText('Multifactorial genetic disorder').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Breast Cancer').length).toBeGreaterThan(0)
    expect(screen.getByText(/sole subclass represented/i)).toBeInTheDocument()
  })
})
