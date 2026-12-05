import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { Toaster } from 'sonner'
import { AuthProvider } from './context/AuthContext'
import AppLayout from './layouts/AppLayout'
import ProtectedRoute from './routes/ProtectedRoute'
import LandingPage from './pages/LandingPage'
import AuthPage from './pages/AuthPage'
import DashboardPage from './pages/DashboardPage'
import PredictPage from './pages/PredictPage'
import ResultPage from './pages/ResultPage'
import HistoryPage from './pages/HistoryPage'
import BatchPredictPage from './pages/BatchPredictPage'
import ModelPerformancePage from './pages/ModelPerformancePage'
import ProfileSettingsPage from './pages/ProfileSettingsPage'

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Toaster position="top-right" richColors closeButton />
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/login" element={<AuthPage defaultMode="login" />} />
          <Route path="/register" element={<AuthPage defaultMode="register" />} />

          <Route
            element={
              <ProtectedRoute>
                <AppLayout />
              </ProtectedRoute>
            }
          >
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/predict" element={<PredictPage />} />
            <Route path="/results/:id" element={<ResultPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/batch" element={<BatchPredictPage />} />
            <Route path="/performance" element={<ModelPerformancePage />} />
            <Route path="/profile" element={<ProfileSettingsPage initialTab="profile" />} />
            <Route path="/settings" element={<ProfileSettingsPage initialTab="settings" />} />
          </Route>

          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  )
}
