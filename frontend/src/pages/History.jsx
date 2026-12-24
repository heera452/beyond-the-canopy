import React, { useState } from 'react'
import { History as HistoryIcon, Search, Trash2, Eye, X, AudioLines, Camera } from 'lucide-react'
import StatusBadge from '../components/common/StatusBadge'
import EmptyState from '../components/common/EmptyState'
import { useAsyncData } from '../hooks/useAsyncData'
import { getObservations, deleteObservation, extractApiError } from '../services/api'
import { formatDateTime, formatPct, resolveMediaUrl } from '../utils/format'

export default function History() {
  const [search, setSearch] = useState('')
  const [typeFilter, setTypeFilter] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [sort, setSort] = useState('newest')
  const [selected, setSelected] = useState(null)
  const [deleteErr, setDeleteErr] = useState(null)

  const { data, loading, error, reload } = useAsyncData(
    () =>
      getObservations({
        observation_type: typeFilter || undefined,
        status: statusFilter || undefined,
        search: search || undefined,
        sort,
      }),
    [typeFilter, statusFilter, search, sort]
  )

  const handleDelete = async (obs) => {
    const ok = window.confirm(`Delete Observation #${obs.id} (${obs.predicted_species})? This cannot be undone.`)
    if (!ok) return
    setDeleteErr(null)
    try {
      await deleteObservation(obs.id)
      if (selected?.id === obs.id) setSelected(null)
      await reload()
    } catch (err) {
      setDeleteErr(extractApiError(err))
    }
  }

  const rows = data || []

  return (
    <div>
      <div style={{ marginBottom: 18 }}>
        <h1 style={{ margin: 0, fontSize: '1.8rem' }}>Observation History</h1>
        <p style={{ margin: '4px 0 0', color: '#52635B', fontSize: '0.88rem' }}>
          Search, filter, inspect, and manage all recorded audio and image analyses.
        </p>
      </div>

      {/* Filter Bar */}
      <div className="card" style={{ marginBottom: 18, padding: 16 }}>
        <div className="grid-4" style={{ gap: 12 }}>
          <div style={{ position: 'relative' }}>
            <Search size={15} style={{ position: 'absolute', left: 11, top: 11, color: '#788880' }} />
            <input
              className="field-input"
              style={{ paddingLeft: 34 }}
              placeholder="Search species, file, cluster…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
          <select className="field-select" value={typeFilter} onChange={(e) => setTypeFilter(e.target.value)}>
            <option value="">All Modalities</option>
            <option value="audio">Audio Only</option>
            <option value="image">Image Only</option>
          </select>
          <select className="field-select" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="">All Statuses</option>
            <option value="Known Species">Known Species</option>
            <option value="Potentially Unknown">Potentially Unknown</option>
            <option value="Requires Scientific Review">Requires Scientific Review</option>
            <option value="Ambiguous Observation">Ambiguous Observation</option>
            <option value="Environmental Noise">Environmental Noise</option>
          </select>
          <select className="field-select" value={sort} onChange={(e) => setSort(e.target.value)}>
            <option value="newest">Newest First</option>
            <option value="oldest">Oldest First</option>
            <option value="novelty_desc">Highest Novelty</option>
            <option value="confidence_desc">Highest Confidence</option>
            <option value="confidence_asc">Lowest Confidence</option>
          </select>
        </div>
      </div>

      {(error || deleteErr) && (
        <div className="notice notice-error" style={{ marginBottom: 16 }}>{deleteErr || error}</div>
      )}

      {!loading && rows.length === 0 ? (
        <EmptyState
          icon={HistoryIcon}
          title="No matching observations"
          description="Try clearing your search filters or upload a new audio recording or wildlife image."
        />
      ) : (
        <div className="card">
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Modality</th>
                  <th>Predicted Label</th>
                  <th>Status</th>
                  <th>Confidence</th>
                  <th>Novelty</th>
                  <th>Cluster</th>
                  <th>Recorded</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((obs) => (
                  <tr key={obs.id}>
                    <td className="tabular" style={{ fontWeight: 600 }}>#{obs.id}</td>
                    <td style={{ textTransform: 'capitalize' }}>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                        {obs.observation_type === 'audio' ? <AudioLines size={14} color="#1D4938" /> : <Camera size={14} color="#C5A66A" />}
                        {obs.observation_type}
                      </span>
                    </td>
                    <td style={{ fontWeight: 500 }}>
                      {obs.predicted_species}
                      {obs.is_sample_data && <span className="badge badge-sample" style={{ marginLeft: 7 }}>SAMPLE</span>}
                    </td>
                    <td><StatusBadge status={obs.classification_status} /></td>
                    <td className="tabular">{formatPct(obs.confidence)}</td>
                    <td className="tabular">{Number(obs.novelty_score || 0).toFixed(2)}</td>
                    <td>{obs.cluster_id ? <span className="badge badge-cluster">{obs.cluster_id}</span> : '—'}</td>
                    <td style={{ fontSize: '0.79rem', color: '#788880' }}>{formatDateTime(obs.timestamp)}</td>
                    <td>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <button className="btn btn-outline btn-sm" onClick={() => setSelected(obs)} aria-label="View details">
                          <Eye size={13} />
                        </button>
                        <button className="btn btn-danger btn-sm" onClick={() => handleDelete(obs)} aria-label="Delete">
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, marginBottom: 14 }}>
              <div>
                <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', color: '#788880', fontWeight: 700 }}>
                  Observation #{selected.id} · {selected.observation_type.toUpperCase()}
                </div>
                <h2 style={{ margin: '4px 0 6px', fontSize: '1.42rem' }}>{selected.predicted_species}</h2>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <StatusBadge status={selected.classification_status} />
                  {selected.cluster_id && <span className="badge badge-cluster">{selected.cluster_id}</span>}
                  {selected.is_sample_data && <span className="badge badge-sample">SAMPLE</span>}
                </div>
              </div>
              <button className="btn btn-outline btn-sm" onClick={() => setSelected(null)}>
                <X size={16} />
              </button>
            </div>

            {selected.media_url && selected.observation_type === 'audio' && (
              <audio controls src={resolveMediaUrl(selected.media_url)} style={{ width: '100%', marginBottom: 14 }} />
            )}
            {selected.media_url && selected.observation_type === 'image' && (
              <div style={{ background: '#102B23', borderRadius: 10, padding: 8, textAlign: 'center', marginBottom: 14 }}>
                <img
                  src={resolveMediaUrl(selected.media_url)}
                  alt={selected.predicted_species}
                  style={{ maxWidth: '100%', maxHeight: 260, borderRadius: 8 }}
                />
              </div>
            )}

            {selected.analysis_details?.spectrogram_image && (
              <img
                src={selected.analysis_details.spectrogram_image}
                alt="Spectrogram"
                style={{ width: '100%', borderRadius: 10, marginBottom: 14, border: '1px solid #102B23' }}
              />
            )}

            <div className="grid-3" style={{ gap: 10, marginBottom: 14 }}>
              <div style={{ padding: 10, borderRadius: 9, background: '#faf9f4', border: '1px solid #ECEAE0' }}>
                <div style={{ fontSize: '0.7rem', color: '#788880', fontWeight: 600 }}>CONFIDENCE</div>
                <div className="tabular" style={{ fontWeight: 700, fontSize: '1.1rem' }}>{formatPct(selected.confidence)}</div>
              </div>
              <div style={{ padding: 10, borderRadius: 9, background: '#faf9f4', border: '1px solid #ECEAE0' }}>
                <div style={{ fontSize: '0.7rem', color: '#788880', fontWeight: 600 }}>NOVELTY</div>
                <div className="tabular" style={{ fontWeight: 700, fontSize: '1.1rem' }}>{Number(selected.novelty_score || 0).toFixed(2)}</div>
              </div>
              <div style={{ padding: 10, borderRadius: 9, background: '#faf9f4', border: '1px solid #ECEAE0' }}>
                <div style={{ fontSize: '0.7rem', color: '#788880', fontWeight: 600 }}>RECORDED</div>
                <div style={{ fontWeight: 600, fontSize: '0.82rem', marginTop: 3 }}>{formatDateTime(selected.timestamp)}</div>
              </div>
            </div>

            <p style={{ fontSize: '0.87rem', lineHeight: 1.6, color: '#1D2923', margin: '0 0 12px' }}>
              {selected.explanation}
            </p>
            <div style={{ fontSize: '0.78rem', color: '#788880' }}>
              Model used: <strong>{selected.model_used || '—'}</strong> · Source file: {selected.original_filename || '—'}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

