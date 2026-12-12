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

globalThis.ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
}

describe('ResultPage SHAP explainability rendering', () => {
  it('renders Stage 1 and Stage 2 SHAP explanations when Stage 2 classifier ran', () => {
    const samplePrediction = {
      id: 42,
      patient_id: 7,
      patient_reference: 'PT-SHAP-42',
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
      disease_model_name: 'Random Forest',
      disease_model_version: '1.0.0',
      disease_prediction_basis: 'stage2_classifier',
      shap_explanations: {
        stage1: {
          stage: 'Stage 1 - Genetic Disorder Classification',
          explainer_type: 'LinearExplainer',
          model_name: 'Logistic Regression',
          explained_class: 'Single gene inherited disease',
          base_value: 1.6488,
          unit: 'log_odds',
          features: [
            {
              feature: 'BRCA1_Expression',
              label: 'BRCA1 Expression',
              raw_value: 0.36,
              shap_value: 0.62,
              abs_shap: 0.62,
              direction: 'positive',
            },
            {
              feature: 'Age',
              label: 'Age',
              raw_value: 48,
              shap_value: -0.05,
              abs_shap: 0.05,
              direction: 'negative',
            },
          ],
        },
        stage2: {
          stage: 'Stage 2 - Specific Disease Classification',
          explainer_type: 'TreeExplainer',
          model_name: 'Random Forest',
          explained_class: 'Thalassemia',
          base_value: 0.2475,
          unit: 'probability',
          features: [
            {
              feature: 'Fetal_Hemoglobin',
              label: 'Fetal Hemoglobin',
              raw_value: 13.14,
              shap_value: 0.28,
              abs_shap: 0.28,
              direction: 'positive',
            },
          ],
        },
      },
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

    expect(screen.getByText(/SHAP Model Explainability/i)).toBeInTheDocument()
    expect(screen.getByText(/SHAP LinearExplainer/i)).toBeInTheDocument()
    expect(screen.getByText(/SHAP TreeExplainer/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Increases likelihood/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Decreases likelihood/i).length).toBeGreaterThan(0)
  })

  it('omits Stage 2 SHAP and shows dataset-mapping notice for Multifactorial Breast Cancer', () => {
    const mfPrediction = {
      id: 43,
      patient_id: 8,
      patient_reference: 'PT-SHAP-43',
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
      disease_model_name: 'Random Forest',
      disease_model_version: '1.0.0',
      disease_prediction_basis: 'dataset_single_subclass',
      shap_explanations: {
        stage1: {
          stage: 'Stage 1 - Genetic Disorder Classification',
          explainer_type: 'LinearExplainer',
          model_name: 'Logistic Regression',
          explained_class: 'Multifactorial genetic disorder',
          base_value: -1.6488,
          unit: 'log_odds',
          features: [
            {
              feature: 'BRCA1_Expression',
              label: 'BRCA1 Expression',
              raw_value: 0.79,
              shap_value: 1.41,
              abs_shap: 1.41,
              direction: 'positive',
            },
          ],
        },
        stage2: null,
      },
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

    expect(screen.getByText(/SHAP LinearExplainer/i)).toBeInTheDocument()
    expect(screen.queryByText(/SHAP TreeExplainer/i)).not.toBeInTheDocument()
    expect(screen.getByText(/Stage 2 SHAP Explainability Not Applicable/i)).toBeInTheDocument()
  })
})
