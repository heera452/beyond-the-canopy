import axios from 'axios'

const RAW_API_URL =
  import.meta.env.VITE_API_URL ||
  import.meta.env.VITE_API_BASE_URL ||
  ''

export function normalizeApiBaseUrl(rawUrl) {
  const trimmed = String(rawUrl || '').trim().replace(/\/+$/, '')
  if (!trimmed) return '/api'
  // Collapse any trailing /api segments so requests always use /api exactly once
  const withoutApi = trimmed.replace(/(\/api)+$/i, '')
  return withoutApi ? `${withoutApi}/api` : '/api'
}

export const API_BASE_URL = normalizeApiBaseUrl(RAW_API_URL)
export const BACKEND_ORIGIN = API_BASE_URL.replace(/\/api$/i, '')

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
})

// Friendly error normalization
export function extractApiError(err) {
  if (err?.response?.data?.detail) {
    return typeof err.response.data.detail === 'string'
      ? err.response.data.detail
      : JSON.stringify(err.response.data.detail)
  }
  if (err?.code === 'ECONNABORTED') {
    return 'Request timed out. If a pretrained model is downloading for the first time, please retry in a moment.'
  }
  if (err?.message === 'Network Error') {
    const target = BACKEND_ORIGIN || 'http://localhost:8000'
    return `Cannot reach EcoSage AI backend at ${target}. Please ensure the backend service is running and allows CORS from this origin.`
  }
  return err?.message || 'An unexpected error occurred.'
}

export const getHealth = () => api.get('/health').then((r) => r.data)
export const getDashboardStats = () => api.get('/dashboard/stats').then((r) => r.data)
export const getObservations = (params = {}) => api.get('/observations', { params }).then((r) => r.data)
export const getObservation = (id) => api.get(`/observations/${id}`).then((r) => r.data)
export const deleteObservation = (id) => api.delete(`/observations/${id}`).then((r) => r.data)
export const getDiscoveries = (method = 'dbscan') =>
  api.get('/discoveries', { params: { method } }).then((r) => r.data)
export const recomputeDiscoveries = (method = 'dbscan') =>
  api.post('/discoveries/recompute', null, { params: { method } }).then((r) => r.data)
export const getBiodiversityAnalytics = () => api.get('/biodiversity/analytics').then((r) => r.data)
export const getInvestigations = () => api.get('/investigations').then((r) => r.data)
export const updateInvestigation = (id, payload) =>
  api.patch(`/investigations/${id}`, payload).then((r) => r.data)
export const exportInvestigationsUrl = () => `${API_BASE_URL}/investigations/export`
export const fuseMultimodal = (payload) => api.post('/multimodal/fuse', payload).then((r) => r.data)
export const seedSampleData = () => api.post('/demo/seed').then((r) => r.data)
export const clearSampleData = () => api.delete('/demo/clear').then((r) => r.data)

export const analyzeAudio = (file, metadata = {}) => {
  const form = new FormData()
  form.append('file', file)
  if (metadata.habitat) form.append('habitat', metadata.habitat)
  if (metadata.location) form.append('location', metadata.location)
  if (metadata.temperature !== undefined && metadata.temperature !== '') {
    form.append('temperature', metadata.temperature)
  }
  if (metadata.environmental_conditions) {
    form.append('environmental_conditions', metadata.environmental_conditions)
  }
  return api.post('/audio/analyze', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  }).then((r) => r.data)
}

export const analyzeImage = (file, metadata = {}) => {
  const form = new FormData()
  form.append('file', file)
  if (metadata.habitat) form.append('habitat', metadata.habitat)
  if (metadata.location) form.append('location', metadata.location)
  if (metadata.temperature !== undefined && metadata.temperature !== '') {
    form.append('temperature', metadata.temperature)
  }
  if (metadata.environmental_conditions) {
    form.append('environmental_conditions', metadata.environmental_conditions)
  }
  return api.post('/image/analyze', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  }).then((r) => r.data)
}

// Mission 02 – The Ghost Population API helpers
export const getGhostOverview = () => api.get('/ghost/overview').then((r) => r.data)
export const getGhostInventory = () => api.get('/ghost/inventory').then((r) => r.data)
export const getGhostDataQuality = () => api.get('/ghost/data-quality').then((r) => r.data)
export const getGhostOccupancy = (params = {}) => api.get('/ghost/occupancy', { params }).then((r) => r.data)
export const getGhostChanges = (params = {}) => api.get('/ghost/changes', { params }).then((r) => r.data)
export const getGhostUncertainty = () => api.get('/ghost/uncertainty').then((r) => r.data)
export const getGhostRegions = () => api.get('/ghost/regions').then((r) => r.data)
export const getGhostSites = (params = {}) => api.get('/ghost/sites', { params }).then((r) => r.data)
export const getGhostOptimize = (params = {}) => api.get('/ghost/optimize', { params }).then((r) => r.data)
export const postGhostOptimize = (payload = {}) => api.post('/ghost/optimize', payload).then((r) => r.data)
export const recomputeGhostPipeline = () => api.post('/ghost/recompute').then((r) => r.data)
export const getGhostExportUrl = (format = 'json') => `${API_BASE_URL}/ghost/export?format=${format}`

