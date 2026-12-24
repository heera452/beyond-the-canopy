import { BACKEND_ORIGIN } from '../services/api'

export function formatPct(val, digits = 1) {
  const n = Number(val ?? 0)
  return `${(n * 100).toFixed(digits)}%`
}

export function formatDateTime(iso) {
  if (!iso) return '—'
  try {
    return new Date(iso).toLocaleString(undefined, {
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return iso
  }
}

export function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function statusBadgeClass(status) {
  switch (status) {
    case 'Known Species':
      return 'badge-known'
    case 'Potentially Unknown':
      return 'badge-unknown'
    case 'Requires Scientific Review':
      return 'badge-review'
    case 'Environmental Noise':
      return 'badge-noise'
    default:
      return 'badge-ambiguous'
  }
}

export function priorityBadgeClass(priority) {
  switch (priority) {
    case 'Critical':
      return 'badge-review'
    case 'High':
      return 'badge-unknown'
    case 'Medium':
      return 'badge-ambiguous'
    default:
      return 'badge-known'
  }
}

export function resolveMediaUrl(mediaUrl) {
  if (!mediaUrl) return null
  if (mediaUrl.startsWith('http://') || mediaUrl.startsWith('https://')) return mediaUrl
  if (BACKEND_ORIGIN) {
    const normalizedPath = mediaUrl.startsWith('/') ? mediaUrl : `/${mediaUrl}`
    return `${BACKEND_ORIGIN}${normalizedPath}`
  }
  return mediaUrl
}

