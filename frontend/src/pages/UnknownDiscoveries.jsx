import React, { useState } from 'react'
import { Sparkles, AlertTriangle, RefreshCw, GitMerge, ShieldAlert } from 'lucide-react'
import StatusBadge from '../components/common/StatusBadge'
import EmptyState from '../components/common/EmptyState'
import { useAsyncData } from '../hooks/useAsyncData'
import {
  getDiscoveries,
  recomputeDiscoveries,
  getObservations,
  fuseMultimodal,
  extractApiError,
} from '../services/api'
import { formatDateTime, formatPct, priorityBadgeClass } from '../utils/format'

export default function UnknownDiscoveries() {
  const [method, setMethod] = useState('dbscan')
  const { data, loading, error, setData } = useAsyncData(() => getDiscoveries(method), [method])
  const { data: allObs } = useAsyncData(() => getObservations({}), [])
  const [reclustering, setReclustering] = useState(false)
  const [reclusterMsg, setReclusterMsg] = useState(null)

  const handleRecluster = async () => {
    setReclustering(true)
    setReclusterMsg(null)
    try {
      const res = await recomputeDiscoveries(method)
      setData(res)
      setReclusterMsg({
        type: 'success',
        text: `Clusters recomputed and saved using ${method.toUpperCase()} (${res.clusters?.length || 0} cluster(s)).`,
      })
    } catch (err) {
      setReclusterMsg({ type: 'error', text: extractApiError(err) })
    } finally {
      setReclustering(false)
    }
  }

  // Interactive Multimodal Evidence Fusion tool
  const [audioId, setAudioId] = useState('')
  const [imageId, setImageId] = useState('')
  const [explicitPair, setExplicitPair] = useState(false)
  const [fusionResult, setFusionResult] = useState(null)
  const [fusionErr, setFusionErr] = useState(null)
  const [fusing, setFusing] = useState(false)

  const audioOptions = (allObs || []).filter((o) => o.observation_type === 'audio')
  const imageOptions = (allObs || []).filter((o) => o.observation_type === 'image')

  const handleFuse = async () => {
    setFusing(true)
    setFusionErr(null)
    setFusionResult(null)
    try {
      const res = await fuseMultimodal({
        audio_observation_id: audioId ? Number(audioId) : null,
        image_observation_id: imageId ? Number(imageId) : null,
        explicitly_paired: explicitPair,
      })
      setFusionResult(res)
    } catch (err) {
      setFusionErr(extractApiError(err))
    } finally {
      setFusing(false)
    }
  }

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 14, marginBottom: 18 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: '1.8rem' }}>Unknown Species Discovery</h1>
          <p style={{ margin: '4px 0 0', color: '#52635B', fontSize: '0.88rem' }}>
            Separates statistical novelty &amp; unsupervised clustering from species classification.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <select
            className="field-select"
            style={{ width: 170 }}
            value={method}
            onChange={(e) => setMethod(e.target.value)}
            aria-label="Clustering algorithm"
          >
            <option value="dbscan">DBSCAN Clustering</option>
            <option value="kmeans">K-Means Clustering</option>
          </select>
          <button className="btn btn-outline btn-sm" onClick={handleRecluster} disabled={loading || reclustering}>
            <RefreshCw size={14} /> {reclustering ? 'Saving…' : 'Re-cluster'}
          </button>
        </div>
      </div>

      {/* Mandatory Scientific Disclaimer */}
      <div className="notice notice-gold" style={{ marginBottom: 20 }}>
        <ShieldAlert size={19} style={{ flexShrink: 0 }} />
        <div>
          <strong>Scientific Protocol:</strong> EcoSage AI NEVER claims to have discovered a new species
          solely because a model exhibits low confidence or feature anomaly. Every flagged record below is a{' '}
          <strong>Potential Unknown Biological Observation</strong> pending expert taxonomic verification.
        </div>
      </div>

      {error && (
        <div className="notice notice-error" style={{ marginBottom: 18 }}>
          <AlertTriangle size={16} /> <div>{error}</div>
        </div>
      )}

      {reclusterMsg && (
        <div
          className={`notice ${reclusterMsg.type === 'error' ? 'notice-error' : 'notice-forest'}`}
          style={{ marginBottom: 18 }}
        >
          <div>{reclusterMsg.text}</div>
        </div>
      )}

      {!loading && data && data.total_unfamiliar === 0 ? (
        <EmptyState
          icon={Sparkles}
          title="No unfamiliar observations flagged"
          description="Upload wildlife audio or camera-trap images — or load labeled sample data from the Dashboard — to populate novelty clusters."
        />
      ) : (
        <>
          {/* Discovered Pattern Clusters */}
          <div style={{ marginBottom: 22 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
              <h2 style={{ margin: 0, fontSize: '1.3rem' }}>Recurring Unfamiliar Clusters</h2>
              <span style={{ fontSize: '0.78rem', color: '#788880' }}>
                Audio: {data?.cluster_method_audio || '—'} · Image: {data?.cluster_method_image || '—'}
              </span>
            </div>
            <div className="grid-3">
              {(data?.clusters || []).map((c) => (
                <div key={c.cluster_id} className="card card-hover">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                    <span className="badge badge-cluster" style={{ fontSize: '0.82rem', padding: '4px 10px' }}>
                      {c.cluster_id}
                    </span>
                    <span className={`badge ${priorityBadgeClass(c.priority)}`}>{c.priority} Priority</span>
                  </div>
                  <div style={{ fontWeight: 700, fontSize: '0.95rem', color: '#102B23', marginBottom: 4 }}>
                    {c.pattern_type}
                  </div>
                  <div style={{ display: 'flex', gap: 16, fontSize: '0.82rem', color: '#52635B', margin: '10px 0' }}>
                    <span><strong className="tabular">{c.count}</strong> observation{c.count === 1 ? '' : 's'}</span>
                    <span>Avg Novelty: <strong className="tabular">{Number(c.avg_novelty || 0).toFixed(2)}</strong></span>
                  </div>
                  <div style={{ fontSize: '0.76rem', color: '#788880' }}>
                    IDs: {(c.observation_ids || []).map((id) => `#${id}`).join(', ')}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Unfamiliar Observations Table */}
          <div className="card" style={{ marginBottom: 22 }}>
            <h3 style={{ margin: '0 0 14px', fontSize: '1.08rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
              Flagged Observations ({data?.total_unfamiliar || 0})
            </h3>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Type</th>
                    <th>Label / Signal</th>
                    <th>Status</th>
                    <th>Confidence</th>
                    <th>Novelty</th>
                    <th>Cluster ID</th>
                    <th>Timestamp</th>
                  </tr>
                </thead>
                <tbody>
                  {(data?.observations || []).map((obs) => (
                    <tr key={obs.id}>
                      <td className="tabular" style={{ fontWeight: 600 }}>#{obs.id}</td>
                      <td style={{ textTransform: 'capitalize' }}>{obs.observation_type}</td>
                      <td style={{ fontWeight: 500 }}>
                        {obs.predicted_species}
                        {obs.is_sample_data && <span className="badge badge-sample" style={{ marginLeft: 8 }}>SAMPLE</span>}
                      </td>
                      <td><StatusBadge status={obs.classification_status} /></td>
                      <td className="tabular">{formatPct(obs.confidence)}</td>
                      <td className="tabular" style={{ fontWeight: 700, color: obs.novelty_score >= 0.7 ? '#9E2A2B' : '#945B12' }}>
                        {Number(obs.novelty_score || 0).toFixed(2)}
                      </td>
                      <td>{obs.cluster_id ? <span className="badge badge-cluster">{obs.cluster_id}</span> : '—'}</td>
                      <td style={{ color: '#788880', fontSize: '0.8rem' }}>{formatDateTime(obs.timestamp)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* Multimodal Evidence Fusion Lab */}
      <div className="card">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 6 }}>
          <GitMerge size={20} color="#1D4938" />
          <h3 style={{ margin: 0, fontSize: '1.12rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
            Multimodal Evidence Fusion Console
          </h3>
        </div>
        <p style={{ margin: '0 0 16px', fontSize: '0.84rem', color: '#52635B' }}>
          Combine audio, image, and ecological evidence with confidence-aware weighting. By default,
          EcoSage AI refuses to merge separate uploads unless you explicitly confirm they belong to the same recording event.
        </p>

        <div className="grid-2" style={{ gap: 14, marginBottom: 14 }}>
          <div>
            <label className="field-label" htmlFor="fuse-audio">Audio Observation (Optional)</label>
            <select id="fuse-audio" className="field-select" value={audioId} onChange={(e) => setAudioId(e.target.value)}>
              <option value="">None selected</option>
              {audioOptions.map((o) => (
                <option key={o.id} value={o.id}>
                  #{o.id} — {o.predicted_species} ({formatPct(o.confidence)})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="field-label" htmlFor="fuse-image">Image Observation (Optional)</label>
            <select id="fuse-image" className="field-select" value={imageId} onChange={(e) => setImageId(e.target.value)}>
              <option value="">None selected</option>
              {imageOptions.map((o) => (
                <option key={o.id} value={o.id}>
                  #{o.id} — {o.predicted_species} ({formatPct(o.confidence)})
                </option>
              ))}
            </select>
          </div>
        </div>

        <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: '0.85rem', color: '#1D2923', marginBottom: 16, cursor: 'pointer' }}>
          <input type="checkbox" checked={explicitPair} onChange={(e) => setExplicitPair(e.target.checked)} />
          Confirm both observations were captured during the <strong>same verified field event</strong>
        </label>

        <div>
          <button className="btn btn-primary btn-sm" onClick={handleFuse} disabled={fusing || (!audioId && !imageId)}>
            <GitMerge size={14} /> {fusing ? 'Fusing Evidence…' : 'Evaluate Evidence Fusion'}
          </button>
        </div>

        {fusionErr && (
          <div className="notice notice-error" style={{ marginTop: 14 }}>{fusionErr}</div>
        )}
        {fusionResult && (
          <div className="notice notice-forest" style={{ marginTop: 14, flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', width: '100%', flexWrap: 'wrap', gap: 8 }}>
              <strong>Result: {fusionResult.fused_prediction}</strong>
              <span className="badge badge-cluster">
                {fusionResult.agreement_status?.replace(/_/g, ' ')} · Conf {formatPct(fusionResult.fused_confidence)}
              </span>
            </div>
            <div style={{ fontSize: '0.83rem' }}>{fusionResult.explanation}</div>
            {(fusionResult.audio_evidence || fusionResult.image_evidence) && (
              <div className="grid-2" style={{ width: '100%', gap: 10, marginTop: 4 }}>
                {fusionResult.audio_evidence && (
                  <div style={{ padding: 10, borderRadius: 8, background: '#FFFFFF', border: '1px solid #bfd7c5', fontSize: '0.78rem' }}>
                    <strong>Audio Evidence</strong>
                    <div>Animal: {fusionResult.audio_evidence.detected_animal || 'None detected'}</div>
                    <div>Sound: {fusionResult.audio_evidence.detected_sound || 'None detected'}</div>
                    <div>
                      Model: <code>{fusionResult.audio_evidence.model_status || 'unknown'}</code>
                      {fusionResult.audio_evidence.is_fallback ? ' (fallback)' : ''}
                    </div>
                  </div>
                )}
                {fusionResult.image_evidence && (
                  <div style={{ padding: 10, borderRadius: 8, background: '#FFFFFF', border: '1px solid #bfd7c5', fontSize: '0.78rem' }}>
                    <strong>Image Evidence</strong>
                    <div>Animal: {fusionResult.image_evidence.detected_animal || 'None detected'}</div>
                    <div>
                      Model: <code>{fusionResult.image_evidence.model_status || 'unknown'}</code>
                      {fusionResult.image_evidence.is_fallback ? ' (fallback)' : ''}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

