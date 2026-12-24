import React, { useEffect, useState } from 'react'
import {
  AudioLines,
  AlertTriangle,
  Info,
  Waves,
  Sparkles,
  FileAudio,
  CheckCircle2,
} from 'lucide-react'
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts'
import DropZone from '../components/upload/DropZone'
import MetadataFields from '../components/upload/MetadataFields'
import StatusBadge from '../components/common/StatusBadge'
import { analyzeAudio, extractApiError } from '../services/api'
import { formatBytes, formatPct } from '../utils/format'

export default function AudioAnalysis() {
  const [file, setFile] = useState(null)
  const [audioUrl, setAudioUrl] = useState(null)
  const [duration, setDuration] = useState(null)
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
      setAudioUrl(null)
      setDuration(null)
      return
    }
    const url = URL.createObjectURL(file)
    setAudioUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const handleAnalyze = async () => {
    if (!file) return
    setAnalyzing(true)
    setError(null)
    try {
      const res = await analyzeAudio(file, metadata)
      setResult(res)
    } catch (err) {
      setError(extractApiError(err))
    } finally {
      setAnalyzing(false)
    }
  }

  const details = result?.analysis_details || {}
  const features = details.audio_features || {}
  const heuristic = details.bioacoustic_heuristic || {}
  const novelty = details.novelty || {}

  return (
    <div>
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ margin: 0, fontSize: '1.8rem' }}>Bio-Acoustic Audio Analysis</h1>
        <p style={{ margin: '4px 0 0', color: '#52635B', fontSize: '0.88rem' }}>
          Upload field recordings (WAV, MP3, OGG, FLAC, M4A). Extracts Librosa MFCCs, mel-spectrogram,
          harmonic ratio, and runs AudioSet classification with novelty gating.
        </p>
      </div>

      <div className="grid-asymmetric" style={{ alignItems: 'start' }}>
        {/* Left: Upload + Controls */}
        <div className="card">
          <DropZone
            accept="audio/*,.wav,.mp3,.ogg,.flac,.m4a,.aac"
            onFileSelect={(f) => {
              setFile(f)
              setResult(null)
              setError(null)
            }}
            icon={AudioLines}
            title="Drop a wildlife audio recording here"
            subtitle="Supports WAV, MP3, OGG, FLAC, M4A (max 25 MB)"
          />

          {file && (
            <div
              style={{
                marginTop: 16,
                padding: 14,
                borderRadius: 12,
                background: '#faf9f4',
                border: '1px solid #E0DDD0',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
                  <FileAudio size={20} color="#1D4938" />
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontWeight: 600, fontSize: '0.88rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {file.name}
                    </div>
                    <div style={{ fontSize: '0.76rem', color: '#788880' }}>
                      {formatBytes(file.size)}
                      {duration != null ? ` · ${duration.toFixed(2)}s` : ''}
                    </div>
                  </div>
                </div>
                <button className="btn btn-outline btn-sm" onClick={() => { setFile(null); setResult(null) }}>
                  Clear
                </button>
              </div>
              {audioUrl && (
                <audio
                  controls
                  src={audioUrl}
                  style={{ width: '100%', height: 38 }}
                  onLoadedMetadata={(e) => setDuration(e.target.duration)}
                />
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

          <div style={{ marginTop: 20, display: 'flex', gap: 12, alignItems: 'center' }}>
            <button
              className="btn btn-primary"
              disabled={!file || analyzing}
              onClick={handleAnalyze}
              style={{ flex: 1 }}
            >
              {analyzing ? (
                <>
                  <span className="spinner" /> Analyzing Acoustic Signal…
                </>
              ) : (
                <>
                  <Waves size={17} /> Analyze Audio Recording
                </>
              )}
            </button>
          </div>
          {analyzing && (
            <p style={{ margin: '10px 0 0', fontSize: '0.78rem', color: '#52635B', textAlign: 'center' }}>
              Resampling audio, generating mel-spectrogram, running classifier &amp; novelty checks…
              (First run may download pretrained AST weights if online.)
            </p>
          )}
        </div>

        {/* Right: Quick Pipeline Status Guide */}
        <div className="card" style={{ background: '#102B23', color: '#F5F3E9' }}>
          <h3 style={{ margin: '0 0 12px', color: '#F5F3E9', fontSize: '1.15rem' }}>
            Acoustic Processing Pipeline
          </h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12, fontSize: '0.84rem', color: 'rgba(245,243,233,0.82)' }}>
            {[
              ['1. Signal Preprocessing', 'Librosa loads and resamples recording to 16 kHz mono (up to 60s).'],
              ['2. Feature Extraction', 'Computes 13 MFCCs, spectral centroid, bandwidth, rolloff, flatness, SNR & HPSS harmonic ratio.'],
              ['3. Pretrained Classification', 'Uses MIT AST (AudioSet-527) when weights are loaded. Transparently falls back to acoustic heuristics if offline — never fakes species IDs.'],
              ['4. Novelty Detection', 'Evaluates confidence thresholds plus Isolation Forest anomaly distance against stored audio vectors.'],
              ['5. Database & Triage', 'Persists results in SQLite; unfamiliar bio-acoustic signals enter the Investigation queue automatically.'],
            ].map(([title, body]) => (
              <div key={title} style={{ borderLeft: '2px solid #C5A66A', paddingLeft: 12 }}>
                <div style={{ fontWeight: 600, color: '#F5F3E9' }}>{title}</div>
                <div style={{ fontSize: '0.79rem', color: 'rgba(245,243,233,0.68)', marginTop: 2 }}>{body}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Results Section */}
      {result && (
        <div style={{ marginTop: 24, display: 'flex', flexDirection: 'column', gap: 18 }}>
          {/* Honest Fallback / Model Notice */}
          {details.is_fallback && (
            <div className="notice notice-gold">
              <Info size={18} style={{ flexShrink: 0 }} />
              <div>
                <strong>Transparent Fallback Active:</strong> {details.limitation_note}
              </div>
            </div>
          )}

          {/* Top Summary Card */}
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

            {/* Detected Animal Name & Animal Sound Readout */}
            <div className="grid-2" style={{ marginTop: 20, gap: 14 }}>
              <div style={{ padding: 16, borderRadius: 12, background: '#E6F0E8', border: '1px solid #bfd7c5' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.07em', color: '#1D4938', fontWeight: 700, marginBottom: 4 }}>
                  Detected Animal
                </div>
                <div className="font-display" style={{ fontSize: '1.45rem', fontWeight: 700, color: '#102B23', lineHeight: 1.2 }}>
                  {details.detected_animal || 'No animal clearly detected'}
                </div>
                <div className="tabular" style={{ fontSize: '0.78rem', color: '#52635B', marginTop: 4 }}>
                  {details.detected_animal
                    ? `Confidence: ${formatPct(details.detected_animal_confidence || 0)}${details.animal_inferred_from_sound ? ' · inferred from sound' : ''}`
                    : 'Upload a clear animal call or vocalization'}
                </div>
              </div>
              <div style={{ padding: 16, borderRadius: 12, background: '#F7F1E2', border: '1px solid #e2cfa2' }}>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.07em', color: '#7c5c1f', fontWeight: 700, marginBottom: 4 }}>
                  Detected Sound / Vocalization
                </div>
                <div className="font-display" style={{ fontSize: '1.45rem', fontWeight: 700, color: '#102B23', lineHeight: 1.2 }}>
                  {details.detected_sound || result.predicted_species}
                </div>
                <div className="tabular" style={{ fontSize: '0.78rem', color: '#5f4719', marginTop: 4 }}>
                  Confidence: {formatPct(details.detected_sound_confidence ?? result.confidence)}
                </div>
              </div>
            </div>

            {/* Bio vs Noise Indicators */}
            <div className="grid-2" style={{ marginTop: 20, gap: 16 }}>
              <div style={{ padding: 14, borderRadius: 12, background: '#faf9f4', border: '1px solid #ECEAE0' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.84rem', fontWeight: 600, marginBottom: 8 }}>
                  <span>Biological Signal Probability</span>
                  <span className="tabular">{formatPct(details.biological_probability ?? 0)}</span>
                </div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${Math.min(100, (details.biological_probability || 0) * 100)}%`, background: '#1D4938' }} />
                </div>
              </div>
              <div style={{ padding: 14, borderRadius: 12, background: '#faf9f4', border: '1px solid #ECEAE0' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.84rem', fontWeight: 600, marginBottom: 8 }}>
                  <span>Environmental Noise Probability</span>
                  <span className="tabular">{formatPct(details.noise_probability ?? 0)}</span>
                </div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${Math.min(100, (details.noise_probability || 0) * 100)}%`, background: '#5E7C86' }} />
                </div>
              </div>
            </div>
          </div>

          {/* Visualizations: Waveform & Spectrogram */}
          <div className="grid-2">
            <div className="card">
              <h3 style={{ margin: '0 0 12px', fontSize: '1.05rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Amplitude Waveform Envelope
              </h3>
              <div style={{ width: '100%', height: 220 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={details.waveform_points || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                    <XAxis dataKey="t" tickFormatter={(v) => `${Number(v).toFixed(1)}s`} tick={{ fontSize: 11, fill: '#52635B' }} />
                    <YAxis tick={{ fontSize: 11, fill: '#52635B' }} />
                    <Tooltip formatter={(v) => [Number(v).toFixed(4), 'Peak Amp']} labelFormatter={(l) => `Time: ${Number(l).toFixed(2)}s`} />
                    <Area type="monotone" dataKey="amp" stroke="#1D4938" fill="#79A987" fillOpacity={0.35} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <h3 style={{ margin: '0 0 12px', fontSize: '1.05rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Mel Spectrogram (Librosa)
              </h3>
              {details.spectrogram_image ? (
                <img
                  src={details.spectrogram_image}
                  alt="Log-mel spectrogram"
                  style={{ width: '100%', borderRadius: 10, display: 'block', border: '1px solid #102B23' }}
                />
              ) : (
                <div style={{ color: '#788880', fontSize: '0.86rem' }}>Spectrogram unavailable.</div>
              )}
            </div>
          </div>

          {/* Acoustic Features & Top Predictions */}
          <div className="grid-2">
            <div className="card">
              <h3 style={{ margin: '0 0 12px', fontSize: '1.05rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Extracted Acoustic Characteristics
              </h3>
              <div className="grid-2" style={{ gap: 10 }}>
                {[
                  ['Duration', `${Number(details.duration_seconds || 0).toFixed(2)} s`],
                  ['Sample Rate', `${details.sample_rate || 16000} Hz`],
                  ['Dominant Freq', `${Number(features.dominant_frequency_hz || 0).toFixed(0)} Hz`],
                  ['Spectral Centroid', `${Number(features.spectral_centroid_hz || 0).toFixed(0)} Hz`],
                  ['Harmonic Ratio', Number(features.harmonic_ratio || 0).toFixed(3)],
                  ['Spectral Flatness', Number(features.spectral_flatness || 0).toFixed(4)],
                  ['Estimated SNR', `${Number(features.estimated_snr_db || 0).toFixed(1)} dB`],
                  ['Zero Crossing Rate', Number(features.zero_crossing_rate || 0).toFixed(4)],
                ].map(([k, v]) => (
                  <div key={k} style={{ padding: '10px 12px', borderRadius: 9, background: '#faf9f4', border: '1px solid #ECEAE0' }}>
                    <div style={{ fontSize: '0.72rem', color: '#788880', textTransform: 'uppercase', fontWeight: 600 }}>{k}</div>
                    <div className="tabular" style={{ fontSize: '1rem', fontWeight: 700, color: '#102B23', marginTop: 2 }}>{v}</div>
                  </div>
                ))}
              </div>
              {heuristic.signal_type && (
                <div className="notice notice-forest" style={{ marginTop: 12, fontSize: '0.8rem' }}>
                  <CheckCircle2 size={15} style={{ flexShrink: 0 }} />
                  <div><strong>Signal Heuristic:</strong> {heuristic.signal_type}. {heuristic.note}</div>
                </div>
              )}
            </div>

            <div className="card">
              <h3 style={{ margin: '0 0 12px', fontSize: '1.05rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Explainability &amp; Novelty Report
              </h3>
              <p style={{ fontSize: '0.88rem', color: '#1D2923', lineHeight: 1.6, margin: '0 0 14px' }}>
                {result.explanation}
              </p>

              {(details.top_predictions || []).length > 0 && (
                <div style={{ marginBottom: 14 }}>
                  <div style={{ fontSize: '0.76rem', fontWeight: 700, textTransform: 'uppercase', color: '#788880', marginBottom: 8 }}>
                    Top Classifier Outputs
                  </div>
                  {details.top_predictions.map((p, idx) => (
                    <div key={idx} style={{ marginBottom: 8 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: 3 }}>
                        <span>{p.label}</span>
                        <span className="tabular" style={{ fontWeight: 600 }}>{formatPct(p.confidence)}</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${Math.min(100, p.confidence * 100)}%`, background: idx === 0 ? '#1D4938' : '#79A987' }} />
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {((details.top_animal_predictions || []).length > 0 || (details.top_sound_predictions || []).length > 0) && (
                <div className="grid-2" style={{ gap: 12, marginBottom: 14 }}>
                  <div style={{ padding: 10, borderRadius: 9, background: '#faf9f4', border: '1px solid #ECEAE0' }}>
                    <div style={{ fontSize: '0.7rem', fontWeight: 700, textTransform: 'uppercase', color: '#1D4938', marginBottom: 6 }}>
                      Top Animal Scores (AST)
                    </div>
                    {(details.top_animal_predictions || []).map((a, i) => (
                      <div key={i} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', padding: '2px 0' }}>
                        <span>{a.animal}</span>
                        <span className="tabular" style={{ fontWeight: 600 }}>{formatPct(a.confidence)}</span>
                      </div>
                    ))}
                  </div>
                  <div style={{ padding: 10, borderRadius: 9, background: '#faf9f4', border: '1px solid #ECEAE0' }}>
                    <div style={{ fontSize: '0.7rem', fontWeight: 700, textTransform: 'uppercase', color: '#7c5c1f', marginBottom: 6 }}>
                      Top Sound Scores (AST)
                    </div>
                    {(details.top_sound_predictions || []).map((s, i) => (
                      <div key={i} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', padding: '2px 0' }}>
                        <span>{s.sound}</span>
                        <span className="tabular" style={{ fontWeight: 600 }}>{formatPct(s.confidence)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="notice notice-gold" style={{ fontSize: '0.78rem' }}>
                <Sparkles size={15} style={{ flexShrink: 0 }} />
                <div>
                  <strong>Detector:</strong> {novelty.detector_method}.{' '}
                  {novelty.scientific_disclaimer}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

