import { useEffect, useState } from 'react'
import { modelApi } from '../services/api'

export function useModelFeatures() {
  const [features, setFeatures] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    let active = true
    modelApi
      .getFeatures()
      .then(({ data }) => {
        if (active) setFeatures(data.features || [])
      })
      .catch((err) => {
        if (active) setError(err?.message || 'Failed to load model feature schema.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  return { features, loading, error }
}
