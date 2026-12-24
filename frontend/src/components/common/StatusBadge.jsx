import React from 'react'
import { AlertTriangle, CheckCircle2, HelpCircle, VolumeX, Microscope } from 'lucide-react'
import { statusBadgeClass } from '../../utils/format'

const ICONS = {
  'Known Species': CheckCircle2,
  'Potentially Unknown': AlertTriangle,
  'Requires Scientific Review': Microscope,
  'Environmental Noise': VolumeX,
  'Ambiguous Observation': HelpCircle,
}

export default function StatusBadge({ status }) {
  const Icon = ICONS[status] || HelpCircle
  return (
    <span className={`badge ${statusBadgeClass(status)}`}>
      <Icon size={12} />
      {status || 'Ambiguous Observation'}
    </span>
  )
}

