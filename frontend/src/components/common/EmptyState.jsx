import React from 'react'

export default function EmptyState({ icon: Icon, title, description, action }) {
  return (
    <div
      className="card"
      style={{
        textAlign: 'center',
        padding: '44px 24px',
        background: '#fcfbf7',
        borderStyle: 'dashed',
        borderColor: '#cbc6b3',
      }}
    >
      {Icon && (
        <div
          style={{
            width: 52,
            height: 52,
            borderRadius: 14,
            background: '#E6F0E8',
            color: '#1D4938',
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            marginBottom: 14,
          }}
        >
          <Icon size={24} />
        </div>
      )}
      <h3 style={{ margin: '0 0 8px', fontSize: '1.22rem' }}>{title}</h3>
      <p style={{ margin: '0 auto 18px', maxWidth: 460, color: '#52635B', fontSize: '0.9rem' }}>
        {description}
      </p>
      {action}
    </div>
  )
}

