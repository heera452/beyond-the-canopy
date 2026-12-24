import React from 'react'
import { FlaskConical, Trash2 } from 'lucide-react'

export default function SampleBanner({ sampleCount, onClear, clearing }) {
  if (!sampleCount || sampleCount <= 0) return null
  return (
    <div className="notice notice-gold" style={{ marginBottom: 18, alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <FlaskConical size={18} style={{ flexShrink: 0 }} />
        <div>
          <strong>Sample Demonstration Data Active:</strong>{' '}
          {sampleCount} record{sampleCount === 1 ? '' : 's'} shown are explicitly labeled sample entries (marked{' '}
          <span className="badge badge-sample" style={{ padding: '1px 7px' }}>SAMPLE</span>) for walkthrough purposes — not generated from live file inference.
        </div>
      </div>
      {onClear && (
        <button className="btn btn-outline btn-sm" onClick={onClear} disabled={clearing}>
          <Trash2 size={13} />
          {clearing ? 'Clearing…' : 'Remove Sample Data'}
        </button>
      )}
    </div>
  )
}

