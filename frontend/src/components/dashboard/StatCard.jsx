import React from 'react'

export default function StatCard({ label, value, hint, icon: Icon, tone = 'forest' }) {
  const tones = {
    forest: { bg: '#E6F0E8', fg: '#1D4938', accent: '#1D4938' },
    gold: { bg: '#FBF0DF', fg: '#945B12', accent: '#C5A66A' },
    known: { bg: '#E3F1E7', fg: '#1D5E3A', accent: '#1D5E3A' },
    noise: { bg: '#E8EEF0', fg: '#3C555E', accent: '#3C555E' },
    review: { bg: '#FCE8E6', fg: '#9E2A2B', accent: '#9E2A2B' },
  }
  const t = tones[tone] || tones.forest

  return (
    <div className="card card-hover" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <span style={{ fontSize: '0.8rem', fontWeight: 600, color: '#52635B' }}>{label}</span>
        {Icon && (
          <div
            style={{
              width: 36,
              height: 36,
              borderRadius: 10,
              background: t.bg,
              color: t.fg,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <Icon size={18} />
          </div>
        )}
      </div>
      <div className="tabular" style={{ fontSize: '2rem', fontWeight: 700, color: '#102B23', lineHeight: 1.05 }}>
        {value ?? 0}
      </div>
      {hint && <div style={{ fontSize: '0.76rem', color: '#788880' }}>{hint}</div>}
    </div>
  )
}

