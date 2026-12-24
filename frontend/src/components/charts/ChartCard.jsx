import React from 'react'

export default function ChartCard({ title, subtitle, right, children, height = 280 }) {
  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12 }}>
        <div>
          <h3 style={{ margin: 0, fontSize: '1.1rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
            {title}
          </h3>
          {subtitle && (
            <p style={{ margin: '3px 0 0', fontSize: '0.78rem', color: '#788880' }}>{subtitle}</p>
          )}
        </div>
        {right}
      </div>
      <div style={{ width: '100%', height }}>{children}</div>
    </div>
  )
}

