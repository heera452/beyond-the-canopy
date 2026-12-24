import React, { useRef, useState } from 'react'
import { UploadCloud } from 'lucide-react'

export default function DropZone({ accept, onFileSelect, title, subtitle, icon: Icon = UploadCloud }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  const handleFiles = (files) => {
    if (files && files.length > 0) {
      onFileSelect(files[0])
    }
  }

  return (
    <div
      className={`dropzone ${dragging ? 'drag-active' : ''}`}
      onClick={() => inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        handleFiles(e.dataTransfer.files)
      }}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click()
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        style={{ display: 'none' }}
        onChange={(e) => handleFiles(e.target.files)}
      />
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
          marginBottom: 12,
        }}
      >
        <Icon size={24} />
      </div>
      <div style={{ fontWeight: 600, color: '#102B23', fontSize: '0.96rem', marginBottom: 4 }}>
        {title}
      </div>
      <div style={{ fontSize: '0.82rem', color: '#788880' }}>{subtitle}</div>
    </div>
  )
}

