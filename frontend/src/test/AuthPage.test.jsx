import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import { authApi } from '../services/api'

vi.mock('../services/api', () => ({
  api: { interceptors: { request: { use: vi.fn() } } },
  authApi: {
    me: vi.fn(),
    login: vi.fn(),
    register: vi.fn(),
  },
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
  dashboardApi: {
    getStats: vi.fn().mockResolvedValue({
      data: {
        total_patients: 0,
        total_predictions: 0,
        predictions_by_category: {},
        predictions_by_disease: {},
        best_model_name: 'Logistic Regression',
        best_model_accuracy: 0.97,
        best_model_macro_f1: 0.9531,
        model_version: '1.0.0',
        recent_predictions: [],
      },
    }),
    getCharts: vi.fn().mockResolvedValue({
      data: { category_distribution: [], monthly_activity: [] },
    }),
  },
  predictionApi: { list: vi.fn() },
  userApi: { getProfile: vi.fn() },
}))

describe('AuthPage & Protected Routes', () => {
  beforeEach(() => {
    localStorage.clear()
    vi.clearAllMocks()
    window.history.pushState({}, '', '/login')
  })

  it('validates login inputs and handles invalid credentials', async () => {
    render(<App />)

    // Empty submission triggers validation messages
    fireEvent.click(screen.getByRole('button', { name: /Sign In to AGDPM/i }))
    expect(await screen.findByText(/Enter a valid email address/i)).toBeInTheDocument()
    expect(await screen.findByText(/Password is required/i)).toBeInTheDocument()

    // Invalid credentials response
    authApi.login.mockRejectedValueOnce({
      response: { data: { detail: 'Invalid email or password.' } },
    })

    fireEvent.change(screen.getByPlaceholderText('clinician@hospital.org'), {
      target: { value: 'bad@agdpm.org' },
    })
    fireEvent.change(screen.getByPlaceholderText('••••••••'), {
      target: { value: 'WrongPassword!' },
    })
    fireEvent.click(screen.getByRole('button', { name: /Sign In to AGDPM/i }))

    await waitFor(() => expect(authApi.login).toHaveBeenCalledTimes(1))
    expect(localStorage.getItem('agdpm_token')).toBeNull()
  })

  it('logs in successfully, stores JWT, accesses dashboard, and logs out', async () => {
    authApi.login.mockResolvedValueOnce({
      data: {
        access_token: 'jwt-token-123',
        user: { id: 1, full_name: 'Dr. Alice', email: 'alice@agdpm.org' },
      },
    })

    render(<App />)
    fireEvent.change(screen.getByPlaceholderText('clinician@hospital.org'), {
      target: { value: 'alice@agdpm.org' },
    })
    fireEvent.change(screen.getByPlaceholderText('••••••••'), {
      target: { value: 'StrongPass123!' },
    })
    fireEvent.click(screen.getByRole('button', { name: /Sign In to AGDPM/i }))

    expect(await screen.findByRole('heading', { name: /Clinical Overview/i })).toBeInTheDocument()
    expect(localStorage.getItem('agdpm_token')).toBe('jwt-token-123')

    // Logout clears token and navigates back to /login
    fireEvent.click(screen.getByRole('button', { name: /Logout/i }))
    expect(await screen.findByRole('button', { name: /Sign In to AGDPM/i })).toBeInTheDocument()
    expect(localStorage.getItem('agdpm_token')).toBeNull()
  })

  it('redirects unauthenticated access to protected routes to /login', async () => {
    window.history.pushState({}, '', '/dashboard')
    render(<App />)
    expect(await screen.findByRole('button', { name: /Sign In to AGDPM/i })).toBeInTheDocument()
  })
})
