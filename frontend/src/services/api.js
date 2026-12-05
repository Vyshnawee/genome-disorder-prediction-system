import axios from 'axios'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api'

export const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
})

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('agdpm_token')
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

export const authApi = {
  register: (data) => api.post('/auth/register', data),
  login: (data) => api.post('/auth/login', data),
  me: () => api.get('/auth/me'),
}

export const userApi = {
  getProfile: () => api.get('/users/me'),
  updateProfile: (data) => api.put('/users/me', data),
  changePassword: (data) => api.put('/users/me/password', data),
}

export const modelApi = {
  getInfo: () => api.get('/model/info'),
  getMetrics: () => api.get('/model/metrics'),
  getFeatures: () => api.get('/model/features'),
}

export const dashboardApi = {
  getStats: () => api.get('/dashboard/stats'),
  getCharts: () => api.get('/dashboard/charts'),
}

export const predictionApi = {
  predictSingle: (data) => api.post('/predict', data),
  predictBatch: (formData, saveRecords = true) =>
    api.post(`/predict/batch?save_records=${saveRecords}`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    }),
  list: (params) => api.get('/predictions', { params }),
  getById: (id) => api.get(`/predictions/${id}`),
  downloadReport: (id) =>
    api.get(`/predictions/${id}/report`, { responseType: 'blob' }),
}
