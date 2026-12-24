import React from 'react'

export default function EcoLogo({ size = 34, showSubtitle = true, light = false }) {
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 11 }}>
      <div
        style={{
          width: size,
          height: size,
          borderRadius: Math.round(size * 0.28),
          background: light
            ? 'linear-gradient(135deg, #79A987 0%, #C5A66A 100%)'
            : 'linear-gradient(135deg, #102B23 0%, #1D4938 100%)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          flexShrink: 0,
          boxShadow: '0 4px 12px rgba(16,43,35,0.22)',
        }}
      >
        <svg width={size * 0.6} height={size * 0.6} viewBox="0 0 24 24" fill="none">
          <path
            d="M12 2C7.2 5.4 4 10.1 4 14.5C4 18.9 7.6 22 12 22C16.4 22 20 18.9 20 14.5C20 10.1 16.8 5.4 12 2Z"
            stroke={light ? '#102B23' : '#F5F3E9'}
            strokeWidth="1.9"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <path
            d="M12 7V19M12 12L8.5 9.5M12 15L15.5 12"
            stroke={light ? '#102B23' : '#C5A66A'}
            strokeWidth="1.8"
            strokeLinecap="round"
          />
        </svg>
      </div>
      <div style={{ lineHeight: 1.15 }}>
        <div
          className="font-display"
          style={{
            fontSize: size * 0.52,
            fontWeight: 700,
            color: light ? '#F5F3E9' : '#102B23',
            letterSpacing: '0.01em',
          }}
        >
          EcoSage <span style={{ color: '#C5A66A' }}>AI</span>
        </div>
        {showSubtitle && (
          <div
            style={{
              fontSize: '0.66rem',
              letterSpacing: '0.12em',
              textTransform: 'uppercase',
              color: light ? 'rgba(245,243,233,0.68)' : '#52635B',
              marginTop: 2,
              fontWeight: 600,
            }}
          >
            Beyond the Canopy
          </div>
        )}
      </div>
    </div>
  )
}

