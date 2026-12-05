import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import App from '../App'

vi.mock('../services/api', () => ({
  api: { interceptors: { request: { use: vi.fn() } } },
  authApi: { me: vi.fn(), login: vi.fn(), register: vi.fn() },
  modelApi: {
    getInfo: vi.fn().mockResolvedValue({
      data: {
        best_model_name: 'Logistic Regression',
        dataset_size: 1000,
        confidence_threshold: 0.8,
      },
    }),
    getFeatures: vi.fn().mockResolvedValue({ data: { feature_count: 12, features: [] } }),
    getMetrics: vi.fn(),
  },
  dashboardApi: { getStats: vi.fn(), getCharts: vi.fn() },
  predictionApi: { list: vi.fn() },
  userApi: { getProfile: vi.fn() },
}))

describe('AGDPM Frontend', () => {
  it('renders the landing page heading and auth navigation', async () => {
    render(<App />)
    expect(
      await screen.findByRole('heading', {
        name: /Advanced Genetic Disorder Prediction Model Empowered with Deep Learning/i,
      })
    ).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Get Started/i })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Login' })).toBeInTheDocument()
  })

  it('navigates to the authentication page when clicking Login', async () => {
    render(<App />)
    const loginLink = await screen.findByRole('link', { name: 'Login' })
    fireEvent.click(loginLink)
    expect(await screen.findByRole('button', { name: /Sign In to AGDPM/i })).toBeInTheDocument()
  })
})
