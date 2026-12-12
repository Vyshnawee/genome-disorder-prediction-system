import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import PredictPage from '../pages/PredictPage'
import { modelApi, predictionApi } from '../services/api'

const MOCK_FEATURES = [
  {
    name: 'Age',
    label: 'Age',
    section: 'Patient Information',
    input_type: 'integer',
    description: 'Patient age.',
    dataset_min: 10,
    dataset_max: 69,
    dataset_mean: 40.0,
    dataset_median: 41.0,
  },
  {
    name: 'Gender',
    label: 'Gender',
    section: 'Patient Information',
    input_type: 'binary',
    description: 'Patient gender.',
    dataset_min: 0,
    dataset_max: 1,
    dataset_mean: 0.49,
    dataset_median: 0,
    allowed_values: [0, 1],
    options: [
      { label: 'Female', value: 0 },
      { label: 'Male', value: 1 },
    ],
  },
  {
    name: 'Family_History',
    label: 'Family History',
    section: 'Patient Information',
    input_type: 'binary',
    description: 'Known family history.',
    dataset_min: 0,
    dataset_max: 1,
    dataset_mean: 0.4,
    dataset_median: 0,
    allowed_values: [0, 1],
    options: [
      { label: 'No', value: 0 },
      { label: 'Yes', value: 1 },
    ],
  },
  {
    name: 'Hemoglobin',
    label: 'Hemoglobin',
    section: 'Blood Test Results',
    input_type: 'float',
    description: 'Hemoglobin.',
    dataset_min: 4.2,
    dataset_max: 17.03,
    dataset_mean: 10.48,
    dataset_median: 10.41,
  },
  {
    name: 'Fetal_Hemoglobin',
    label: 'Fetal Hemoglobin',
    section: 'Blood Test Results',
    input_type: 'float',
    description: 'Fetal hemoglobin.',
    dataset_min: -1.43,
    dataset_max: 28.75,
    dataset_mean: 7.95,
    dataset_median: 4.51,
  },
  {
    name: 'RDW_CV',
    label: 'RDW-CV',
    section: 'Blood Test Results',
    input_type: 'float',
    description: 'RDW-CV.',
    dataset_min: 9.48,
    dataset_max: 23.83,
    dataset_mean: 15.27,
    dataset_median: 14.55,
  },
  {
    name: 'Serum_Ferritin',
    label: 'Serum Ferritin',
    section: 'Blood Test Results',
    input_type: 'float',
    description: 'Serum ferritin.',
    dataset_min: 6.93,
    dataset_max: 193.74,
    dataset_mean: 99.65,
    dataset_median: 105.39,
  },
  {
    name: 'BRCA1_Expression',
    label: 'BRCA1 Expression',
    section: 'Genetic Markers',
    input_type: 'float',
    description: 'BRCA1 expression.',
    dataset_min: -0.11,
    dataset_max: 1.15,
    dataset_mean: 0.31,
    dataset_median: 0.24,
  },
  {
    name: 'p53_Mutation',
    label: 'p53 Mutation',
    section: 'Genetic Markers',
    input_type: 'binary',
    description: 'p53 mutation status.',
    dataset_min: 0,
    dataset_max: 1,
    dataset_mean: 0.15,
    dataset_median: 0,
    allowed_values: [0, 1],
    options: [
      { label: 'Absent', value: 0 },
      { label: 'Present', value: 1 },
    ],
  },
  {
    name: 'IL6_Level',
    label: 'IL-6 Level',
    section: 'Genetic Markers',
    input_type: 'float',
    description: 'IL-6 level.',
    dataset_min: -0.59,
    dataset_max: 34.12,
    dataset_mean: 10.52,
    dataset_median: 6.65,
  },
  {
    name: 'Sweat_Chloride',
    label: 'Sweat Chloride',
    section: 'Other Tests',
    input_type: 'float',
    description: 'Sweat chloride.',
    dataset_min: 18.16,
    dataset_max: 88.8,
    dataset_mean: 46.54,
    dataset_median: 42.5,
  },
  {
    name: 'Sickled_RBC_Percent',
    label: 'Sickled RBC Percentage',
    section: 'Other Tests',
    input_type: 'float',
    description: 'Sickled RBC percentage.',
    dataset_min: -1.66,
    dataset_max: 48.9,
    dataset_mean: 6.71,
    dataset_median: 1.22,
  },
]

vi.mock('../services/api', () => ({
  modelApi: {
    getFeatures: vi.fn(),
  },
  predictionApi: {
    predictSingle: vi.fn(),
  },
}))

describe('PredictPage human-readable categorical inputs', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    modelApi.getFeatures.mockResolvedValue({
      data: { feature_count: 12, features: MOCK_FEATURES },
    })
  })

  it('displays readable categorical options, validates required selections, and converts them to 0/1', async () => {
    predictionApi.predictSingle.mockResolvedValueOnce({
      data: { id: 99, patient_reference: 'PT-UI-99' },
    })

    render(
      <MemoryRouter initialEntries={['/predict']}>
        <Routes>
          <Route path="/predict" element={<PredictPage />} />
          <Route path="/results/:id" element={<div>Result View</div>} />
        </Routes>
      </MemoryRouter>
    )

    // Wait for schema to render
    expect(await screen.findByLabelText(/Gender/i)).toBeInTheDocument()

    // Ensure readable options are shown and raw "Encoded 0/1" is gone
    expect(screen.getByRole('option', { name: 'Female' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'Male' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'Yes' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'No' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'Present' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'Absent' })).toBeInTheDocument()
    expect(screen.queryByText(/Encoded 0/i)).not.toBeInTheDocument()

    // Empty submit shows required validation messages
    fireEvent.click(screen.getByRole('button', { name: /Predict Disorder/i }))
    expect(await screen.findByText(/Please select Gender/i)).toBeInTheDocument()
    expect(await screen.findByText(/Please select Family History/i)).toBeInTheDocument()
    expect(await screen.findByText(/Please select p53 Mutation/i)).toBeInTheDocument()

    // Fill numeric values + human-readable selections (Male=1, Yes=1, Absent=0)
    fireEvent.change(screen.getByLabelText(/^Age/i), { target: { value: '48' } })
    fireEvent.change(screen.getByLabelText(/Gender/i), { target: { value: '1' } })
    fireEvent.change(screen.getByLabelText(/Family History/i), { target: { value: '1' } })
    fireEvent.change(screen.getByLabelText(/^Hemoglobin/i), { target: { value: '7.44' } })
    fireEvent.change(screen.getByLabelText(/Fetal Hemoglobin/i), { target: { value: '13.14' } })
    fireEvent.change(screen.getByLabelText(/RDW-CV/i), { target: { value: '13.67' } })
    fireEvent.change(screen.getByLabelText(/Serum Ferritin/i), { target: { value: '53.63' } })
    fireEvent.change(screen.getByLabelText(/BRCA1 Expression/i), { target: { value: '0.36' } })
    fireEvent.change(screen.getByLabelText(/p53 Mutation/i), { target: { value: '0' } })
    fireEvent.change(screen.getByLabelText(/IL-6 Level/i), { target: { value: '6.09' } })
    fireEvent.change(screen.getByLabelText(/Sweat Chloride/i), { target: { value: '45.37' } })
    fireEvent.change(screen.getByLabelText(/Sickled RBC Percentage/i), { target: { value: '0.62' } })

    fireEvent.click(screen.getByRole('button', { name: /Predict Disorder/i }))

    await waitFor(() => expect(predictionApi.predictSingle).toHaveBeenCalledTimes(1))
    expect(predictionApi.predictSingle).toHaveBeenCalledWith(
      expect.objectContaining({
        Age: 48,
        Gender: 1,
        Family_History: 1,
        p53_Mutation: 0,
        Hemoglobin: 7.44,
      })
    )
    expect(await screen.findByText('Result View')).toBeInTheDocument()
  })
})
