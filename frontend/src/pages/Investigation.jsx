import React, { useState } from 'react'
import { ClipboardCheck, Download, RefreshCw, X, Save } from 'lucide-react'
import StatusBadge from '../components/common/StatusBadge'
import EmptyState from '../components/common/EmptyState'
import { useAsyncData } from '../hooks/useAsyncData'
import {
  getInvestigations,
  updateInvestigation,
  exportInvestigationsUrl,
  extractApiError,
} from '../services/api'
import { formatDateTime, formatPct, priorityBadgeClass } from '../utils/format'

const REVIEW_STATUSES = [
  'Pending Review',
  'Under Investigation',
  'Verified Known',
  'Escalated',
  'Dismissed Noise',
]

export default function Investigation() {
  const { data, loading, error, reload } = useAsyncData(getInvestigations, [])
  const [selected, setSelected] = useState(null)
  const [draft, setDraft] = useState({ priority: 'Medium', review_status: 'Pending Review', scientific_notes: '' })
  const [saving, setSaving] = useState(false)
  const [feedback, setFeedback] = useState(null)

  const openItem = (item) => {
    setSelected(item)
    setFeedback(null)
    setDraft({
      priority: item.priority,
      review_status: item.review_status,
      scientific_notes: item.scientific_notes || '',
    })
  }

  const handleSave = async () => {
    if (!selected) return
    setSaving(true)
    setFeedback(null)
    try {
      await updateInvestigation(selected.id, draft)
      setFeedback({ type: 'success', text: 'Investigation record updated.' })
      await reload()
      setSelected((prev) => (prev ? { ...prev, ...draft } : null))
    } catch (err) {
      setFeedback({ type: 'error', text: extractApiError(err) })
    } finally {
      setSaving(false)
    }
  }

  const records = data || []

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 18 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: '1.8rem' }}>Investigation &amp; Reports</h1>
          <p style={{ margin: '4px 0 0', color: '#52635B', fontSize: '0.88rem' }}>
            Review unusual observations, record scientific field notes, and export CSV reports.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          <button className="btn btn-outline btn-sm" onClick={reload} disabled={loading}>
            <RefreshCw size={14} /> Refresh
          </button>
          <a
            href={exportInvestigationsUrl()}
            className="btn btn-primary btn-sm"
            download="ecosage_investigations_report.csv"
          >
            <Download size={14} /> Export CSV
          </a>
        </div>
      </div>

      {error && <div className="notice notice-error" style={{ marginBottom: 16 }}>{error}</div>}

      {!loading && records.length === 0 ? (
        <EmptyState
          icon={ClipboardCheck}
          title="Investigation queue is clear"
          description="Observations flagged as Potentially Unknown, Ambiguous, or Requiring Scientific Review will appear here automatically."
        />
      ) : (
        <div className="card">
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Obs ID</th>
                  <th>Date &amp; Time</th>
                  <th>Prediction</th>
                  <th>Confidence</th>
                  <th>Cluster</th>
                  <th>Priority</th>
                  <th>Review Status</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {records.map((r) => (
                  <tr key={r.id}>
                    <td className="tabular" style={{ fontWeight: 600 }}>#{r.observation_id}</td>
                    <td style={{ fontSize: '0.79rem', color: '#788880' }}>{formatDateTime(r.timestamp)}</td>
                    <td style={{ fontWeight: 500 }}>
                      {r.predicted_species}
                      {r.is_sample_data && <span className="badge badge-sample" style={{ marginLeft: 7 }}>SAMPLE</span>}
                    </td>
                    <td className="tabular">{formatPct(r.confidence)}</td>
                    <td>{r.cluster_id ? <span className="badge badge-cluster">{r.cluster_id}</span> : '—'}</td>
                    <td><span className={`badge ${priorityBadgeClass(r.priority)}`}>{r.priority}</span></td>
                    <td><span className="badge badge-ambiguous">{r.review_status}</span></td>
                    <td>
                      <button className="btn btn-outline btn-sm" onClick={() => openItem(r)}>
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Detail & Review Modal */}
      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, marginBottom: 14 }}>
              <div>
                <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', letterSpacing: '0.07em', color: '#788880', fontWeight: 700 }}>
                  Investigation #{selected.id} · Observation #{selected.observation_id}
                </div>
                <h2 style={{ margin: '4px 0 6px', fontSize: '1.45rem' }}>{selected.predicted_species}</h2>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <StatusBadge status={selected.classification_status} />
                  {selected.cluster_id && <span className="badge badge-cluster">{selected.cluster_id}</span>}
                  {selected.is_sample_data && <span className="badge badge-sample">SAMPLE</span>}
                </div>
              </div>
              <button className="btn btn-outline btn-sm" onClick={() => setSelected(null)} aria-label="Close">
                <X size={16} />
              </button>
            </div>

            <div className="notice notice-forest" style={{ marginBottom: 14, fontSize: '0.83rem' }}>
              <div>
                <strong>Evidence Summary:</strong> {selected.explanation || 'No summary recorded.'}
                <br />
                <strong>Detection Method:</strong> {selected.detection_method || 'Confidence Threshold Gate'} ·{' '}
                <strong>Novelty:</strong> {Number(selected.novelty_score || 0).toFixed(2)}
              </div>
            </div>

            {selected.ecological_metadata && (
              <div style={{ fontSize: '0.82rem', color: '#52635B', marginBottom: 14 }}>
                <strong>Habitat:</strong> {selected.ecological_metadata.habitat || 'Unspecified'} ·{' '}
                <strong>Location:</strong> {selected.ecological_metadata.location || 'Unspecified'}
                {selected.ecological_metadata.temperature != null ? ` · ${selected.ecological_metadata.temperature}°C` : ''}
              </div>
            )}

            <div className="grid-2" style={{ gap: 12, marginBottom: 12 }}>
              <div>
                <label className="field-label" htmlFor="inv-priority">Priority</label>
                <select
                  id="inv-priority"
                  className="field-select"
                  value={draft.priority}
                  onChange={(e) => setDraft({ ...draft, priority: e.target.value })}
                >
                  <option value="Low">Low</option>
                  <option value="Medium">Medium</option>
                  <option value="High">High</option>
                  <option value="Critical">Critical</option>
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="inv-status">Review Status</label>
                <select
                  id="inv-status"
                  className="field-select"
                  value={draft.review_status}
                  onChange={(e) => setDraft({ ...draft, review_status: e.target.value })}
                >
                  {REVIEW_STATUSES.map((s) => (
                    <option key={s} value={s}>{s}</option>
                  ))}
                </select>
              </div>
            </div>

            <div style={{ marginBottom: 14 }}>
              <label className="field-label" htmlFor="inv-notes">Scientific Notes</label>
              <textarea
                id="inv-notes"
                rows={4}
                className="field-textarea"
                placeholder="Document acoustic harmonics, morphological cues, cross-references (BirdCLEF/iNaturalist), or follow-up actions…"
                value={draft.scientific_notes}
                onChange={(e) => setDraft({ ...draft, scientific_notes: e.target.value })}
              />
            </div>

            {feedback && (
              <div className={`notice ${feedback.type === 'error' ? 'notice-error' : 'notice-forest'}`} style={{ marginBottom: 12 }}>
                {feedback.text}
              </div>
            )}

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
              <button className="btn btn-outline" onClick={() => setSelected(null)}>Close</button>
              <button className="btn btn-primary" onClick={handleSave} disabled={saving}>
                <Save size={15} /> {saving ? 'Saving…' : 'Save Review Update'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

