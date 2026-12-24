import React, { useEffect, useState } from 'react'
import {
  Camera,
  AlertTriangle,
  Info,
  Eye,
  Sparkles,
  Image as ImageIcon,
} from 'lucide-react'
import DropZone from '../components/upload/DropZone'
import MetadataFields from '../components/upload/MetadataFields'
import StatusBadge from '../components/common/StatusBadge'
import { analyzeImage, extractApiError } from '../services/api'
import { formatBytes, formatPct } from '../utils/format'

export default function ImageAnalysis() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [dims, setDims] = useState(null)
  const [showSaliency, setShowSaliency] = useState(false)
  const [metadata, setMetadata] = useState({
    habitat: '',
    location: '',
    temperature: '',
    environmental_conditions: '',
  })
  const [analyzing, setAnalyzing] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null)
      setDims(null)
      return
    }
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const handleAnalyze = async () => {
    if (!file) return
    setAnalyzing(true)
    setError(null)
    setShowSaliency(false)
    try {
      const res = await analyzeImage(file, metadata)
      setResult(res)
    } catch (err) {
      setError(extractApiError(err))
    } finally {
      setAnalyzing(false)
    }
  }

  const details = result?.analysis_details || {}
  const imgMeta = details.image_metadata || {}
  const metrics = details.image_metrics || {}
  const novelty = details.novelty || {}

  return (
    <div>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ margin: 0, fontSize: '1.8rem' }}>Wildlife Image Analysis</h1>
        <p style={{ margin: '4px 0 0', color: '#52635B', fontSize: '0.88rem' }}>
          Upload camera-trap photographs (JPG, PNG, WEBP, BMP). Runs OpenCV quality inspection and
          pretrained Torchvision ResNet-50 recognition with feature-space novelty checks.
        </p>
      </div>

      <div className="grid-asymmetric" style={{ alignItems: 'start' }}>
        <div className="card">
          <DropZone
            accept="image/*,.jpg,.jpeg,.png,.webp,.bmp"
            onFileSelect={(f) => {
              setFile(f)
              setResult(null)
              setError(null)
              setShowSaliency(false)
            }}
            icon={Camera}
            title="Drop a wildlife / camera-trap image here"
            subtitle="Supports JPG, PNG, WEBP, BMP (max 15 MB)"
          />

          {file && previewUrl && (
            <div style={{ marginTop: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.84rem', fontWeight: 600 }}>
                  <ImageIcon size={16} color="#1D4938" />
                  <span>{file.name}</span>
                  <span style={{ color: '#788880', fontWeight: 400 }}>
                    ({formatBytes(file.size)}{dims ? ` · ${dims.w}×${dims.h}px` : ''})
                  </span>
                </div>
                <button className="btn btn-outline btn-sm" onClick={() => { setFile(null); setResult(null) }}>
                  Clear
                </button>
              </div>
              <div style={{ borderRadius: 12, overflow: 'hidden', border: '1px solid #E0DDD0', background: '#102B23', maxHeight: 340, display: 'flex', justifyContent: 'center' }}>
                <img
                  src={showSaliency && details.saliency_image ? details.saliency_image : previewUrl}
                  alt="Preview"
                  style={{ maxWidth: '100%', maxHeight: 340, objectFit: 'contain' }}
                  onLoad={(e) => setDims({ w: e.target.naturalWidth, h: e.target.naturalHeight })}
                />
              </div>
              {details.saliency_image && (
                <div style={{ marginTop: 10, display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
                  <button
                    className={`btn btn-sm ${showSaliency ? 'btn-primary' : 'btn-outline'}`}
                    onClick={() => setShowSaliency((s) => !s)}
                  >
                    <Eye size={14} /> {showSaliency ? 'Showing Edge-Saliency Overlay' : 'Show OpenCV Edge-Saliency Overlay'}
                  </button>
                  <span style={{ fontSize: '0.73rem', color: '#788880' }}>
                    Edge-density visualization — not a species bounding-box detector
                  </span>
                </div>
              )}
            </div>
          )}

          <MetadataFields value={metadata} onChange={setMetadata} />

          {error && (
            <div className="notice notice-error" style={{ marginTop: 16 }}>
              <AlertTriangle size={16} style={{ flexShrink: 0 }} />
              <div>{error}</div>
            </div>
          )}

          <button
            className="btn btn-primary"
            style={{ width: '100%', marginTop: 20 }}
            disabled={!file || analyzing}
            onClick={handleAnalyze}
          >
            {analyzing ? (
              <>
                <span className="spinner" /> Analyzing Wildlife Image…
              </>
            ) : (
              <>
                <Camera size={17} /> Analyze Wildlife Image
              </>
            )}
          </button>
        </div>

        {/* Right: Honest Model Scope Panel */}
        <div className="card" style={{ background: '#102B23', color: '#F5F3E9' }}>
          <h3 style={{ margin: '0 0 12px', color: '#F5F3E9', fontSize: '1.15rem' }}>
            Vision Scope &amp; Limitations
          </h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12, fontSize: '0.84rem', color: 'rgba(245,243,233,0.82)' }}>
            <div style={{ borderLeft: '2px solid #C5A66A', paddingLeft: 12 }}>
              <div style={{ fontWeight: 600, color: '#F5F3E9' }}>Pretrained Model</div>
              <div style={{ fontSize: '0.79rem', color: 'rgba(245,243,233,0.68)', marginTop: 2 }}>
                Torchvision ResNet-50 (ImageNet-1K) extracts coarse animal/object labels and 64-d pooled feature embeddings for similarity checks.
              </div>
            </div>
            <div style={{ borderLeft: '2px solid #79A987', paddingLeft: 12 }}>
              <div style={{ fontWeight: 600, color: '#F5F3E9' }}>Not a Fine-Grained Taxonomy Model</div>
              <div style={{ fontSize: '0.79rem', color: 'rgba(245,243,233,0.68)', marginTop: 2 }}>
                ImageNet-1K cannot distinguish rare endemic species (e.g., Nilgiri fauna). Swap in BioCLIP or an iNaturalist-trained model for production surveys.
              </div>
            </div>
            <div style={{ borderLeft: '2px solid #79A987', paddingLeft: 12 }}>
              <div style={{ fontWeight: 600, color: '#F5F3E9' }}>OpenCV Diagnostics</div>
              <div style={{ fontSize: '0.79rem', color: 'rgba(245,243,233,0.68)', marginTop: 2 }}>
                Measures sharpness (Laplacian variance), brightness, contrast, vegetation coverage, and edge-density saliency regions.
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Results */}
      {result && (
        <div style={{ marginTop: 24, display: 'flex', flexDirection: 'column', gap: 18 }}>
          {details.is_fallback && (
            <div className="notice notice-gold">
              <Info size={18} style={{ flexShrink: 0 }} />
              <div><strong>Transparent Fallback Active:</strong> {details.limitation_note}</div>
            </div>
          )}

          {result.classification_status === 'Potentially Unknown' && (
            <div className="notice notice-gold">
              <AlertTriangle size={18} style={{ flexShrink: 0 }} />
              <div>
                <strong>Potential Unknown Biological Observation:</strong> This image exhibited low model confidence
                or anomalous visual features. It has been queued for scientific review — not classified as a newly discovered species.
              </div>
            </div>
          )}

          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 16, flexWrap: 'wrap' }}>
              <div>
                <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', letterSpacing: '0.08em', color: '#788880', fontWeight: 700, marginBottom: 6 }}>
                  Observation #{result.id} · Saved to Database
                </div>
                <h2 style={{ margin: '0 0 8px', fontSize: '1.6rem' }}>{result.predicted_species}</h2>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                  <StatusBadge status={result.classification_status} />
                  {result.cluster_id && <span className="badge badge-cluster">{result.cluster_id}</span>}
                  <span style={{ fontSize: '0.78rem', color: '#52635B' }}>
                    Model: <strong>{result.model_used}</strong>
                  </span>
                </div>
              </div>
              <div style={{ textAlign: 'right' }}>
                <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', letterSpacing: '0.06em', color: '#788880', fontWeight: 600 }}>
                  Confidence
                </div>
                <div className="tabular" style={{ fontSize: '2.2rem', fontWeight: 700, color: '#1D4938', lineHeight: 1.05 }}>
                  {formatPct(result.confidence)}
                </div>
                <div className="tabular" style={{ fontSize: '0.78rem', color: '#52635B', marginTop: 4 }}>
                  Novelty Score: <strong>{Number(result.novelty_score || 0).toFixed(2)}</strong>
                </div>
              </div>
            </div>

            {/* Detected Animal Name & Sound Status Readout */}
            <div className="grid-2" style={{ marginTop: 20, gap: 14 }}>
              <div style={{ padding: 16, borderRadius: 12, background: '#E6F0E8', border: '1px solid #bfd7c5' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.07em', color: '#1D4938', fontWeight: 700, marginBottom: 4 }}>
                  Detected Animal Name
                </div>
                <div className="font-display" style={{ fontSize: '1.45rem', fontWeight: 700, color: '#102B23', lineHeight: 1.2 }}>
                  {details.detected_animal || 'No animal clearly detected'}
                </div>
                <div className="tabular" style={{ fontSize: '0.78rem', color: '#52635B', marginTop: 4 }}>
                  {details.detected_animal
                    ? `${details.animal_group || 'Animal'} · Confidence: ${formatPct(details.detected_animal_confidence ?? result.confidence)}`
                    : `Group: ${details.animal_group || 'Unknown / Non-Animal'}`}
                </div>
              </div>
              <div style={{ padding: 16, borderRadius: 12, background: '#faf9f4', border: '1px solid #E0DDD0' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.07em', color: '#52635B', fontWeight: 700, marginBottom: 4 }}>
                  Animal Sound
                </div>
                <div style={{ fontSize: '1.05rem', fontWeight: 600, color: '#52635B', marginTop: 4 }}>
                  Not analyzed (image only)
                </div>
                <div style={{ fontSize: '0.78rem', color: '#788880', marginTop: 4 }}>
                  Upload an audio recording in Audio Analysis to detect the real animal sound.
                </div>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 style={{ margin: '0 0 12px', fontSize: '1.05rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Image Dimensions &amp; Quality Metrics
              </h3>
              <div className="grid-2" style={{ gap: 10 }}>
                {[
                  ['Dimensions', `${imgMeta.width || '?'} × ${imgMeta.height || '?'} px`],
                  ['Format / Mode', `${imgMeta.format || '—'} / ${imgMeta.mode || '—'}`],
                  ['Brightness', `${Number(metrics.brightness || 0).toFixed(1)} / 255`],
                  ['Sharpness (Laplacian)', Number(metrics.sharpness_laplacian || 0).toFixed(1)],
                  ['Edge Density', Number(metrics.edge_density || 0).toFixed(4)],
                  ['Vegetation Index', formatPct(metrics.vegetation_coverage || 0)],
                ].map(([k, v]) => (
                  <div key={k} style={{ padding: '10px 12px', borderRadius: 9, background: '#faf9f4', border: '1px solid #ECEAE0' }}>
                    <div style={{ fontSize: '0.72rem', color: '#788880', textTransform: 'uppercase', fontWeight: 600 }}>{k}</div>
                    <div className="tabular" style={{ fontSize: '0.98rem', fontWeight: 700, color: '#102B23', marginTop: 2 }}>{v}</div>
                  </div>
                ))}
              </div>
              {(details.quality_notes || []).length > 0 && (
                <div className="notice notice-gold" style={{ marginTop: 12, fontSize: '0.8rem' }}>
                  <AlertTriangle size={15} style={{ flexShrink: 0 }} />
                  <div>{details.quality_notes.join(' ')}</div>
                </div>
              )}
            </div>

            <div className="card">
              <h3 style={{ margin: '0 0 12px', fontSize: '1.05rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Top Predictions &amp; Explainability
              </h3>
              {(details.top_predictions || []).length > 0 && (
                <div style={{ marginBottom: 14 }}>
                  {details.top_predictions.map((p, idx) => (
                    <div key={idx} style={{ marginBottom: 8 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: 3 }}>
                        <span>{p.label} <span style={{ color: '#788880', fontSize: '0.74rem' }}>({p.category.replace(/_/g, ' ')})</span></span>
                        <span className="tabular" style={{ fontWeight: 600 }}>{formatPct(p.confidence)}</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${Math.min(100, p.confidence * 100)}%`, background: idx === 0 ? '#1D4938' : '#79A987' }} />
                      </div>
                    </div>
                  ))}
                </div>
              )}
              <p style={{ fontSize: '0.86rem', color: '#1D2923', lineHeight: 1.6, margin: '0 0 12px' }}>
                {result.explanation}
              </p>
              <div className="notice notice-forest" style={{ fontSize: '0.78rem' }}>
                <Sparkles size={15} style={{ flexShrink: 0 }} />
                <div><strong>Novelty Engine:</strong> {novelty.detector_method}</div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

