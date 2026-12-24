import React from 'react'

export default function MetadataFields({ value, onChange }) {
  const set = (key) => (e) => onChange({ ...value, [key]: e.target.value })

  return (
    <div style={{ marginTop: 18 }}>
      <div style={{ fontSize: '0.82rem', fontWeight: 600, color: '#102B23', marginBottom: 10 }}>
        Optional Ecological Context <span style={{ color: '#788880', fontWeight: 400 }}>(leave blank if unknown — never fabricated)</span>
      </div>
      <div className="grid-2" style={{ gap: 12 }}>
        <div>
          <label className="field-label" htmlFor="meta-habitat">Habitat Type</label>
          <select id="meta-habitat" className="field-select" value={value.habitat} onChange={set('habitat')}>
            <option value="">Unspecified</option>
            <option value="Shola Forest">Shola Forest</option>
            <option value="Cloud Forest">Cloud Forest</option>
            <option value="Montane Grassland">Montane Grassland</option>
            <option value="Tropical Rainforest">Tropical Rainforest</option>
            <option value="Riparian Corridor">Riparian Corridor</option>
            <option value="Wetland Margin">Wetland Margin</option>
            <option value="Scrubland">Scrubland</option>
          </select>
        </div>
        <div>
          <label className="field-label" htmlFor="meta-location">Location / Camera ID</label>
          <input
            id="meta-location"
            className="field-input"
            placeholder="e.g. Nilgiri Ridge Acoustic-03"
            value={value.location}
            onChange={set('location')}
          />
        </div>
        <div>
          <label className="field-label" htmlFor="meta-temp">Temperature (°C)</label>
          <input
            id="meta-temp"
            type="number"
            step="0.1"
            className="field-input"
            placeholder="e.g. 16.5"
            value={value.temperature}
            onChange={set('temperature')}
          />
        </div>
        <div>
          <label className="field-label" htmlFor="meta-cond">Environmental Conditions</label>
          <input
            id="meta-cond"
            className="field-input"
            placeholder="e.g. Misty dawn, light wind"
            value={value.environmental_conditions}
            onChange={set('environmental_conditions')}
          />
        </div>
      </div>
    </div>
  )
}

