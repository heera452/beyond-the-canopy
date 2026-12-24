import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  CheckCircle2,
  AlertTriangle,
  VolumeX,
  AudioLines,
  Camera,
  FlaskConical,
  RefreshCw,
  ArrowRight,
  Sparkles,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  AreaChart,
  Area,
  PieChart,
  Pie,
  Cell,
  Legend,
} from 'recharts'
import StatCard from '../components/dashboard/StatCard'
import ChartCard from '../components/charts/ChartCard'
import StatusBadge from '../components/common/StatusBadge'
import SampleBanner from '../components/common/SampleBanner'
import EmptyState from '../components/common/EmptyState'
import { useAsyncData } from '../hooks/useAsyncData'
import {
  getDashboardStats,
  seedSampleData,
  clearSampleData,
  extractApiError,
} from '../services/api'
import { formatDateTime, formatPct } from '../utils/format'

const PIE_COLORS = ['#1D4938', '#C5A66A', '#79A987', '#5E7C86']

export default function Dashboard() {
  const { data, loading, error, reload } = useAsyncData(getDashboardStats, [])
  const [busyDemo, setBusyDemo] = useState(false)
  const [actionMsg, setActionMsg] = useState(null)

  const handleSeed = async () => {
    setBusyDemo(true)
    setActionMsg(null)
    try {
      const res = await seedSampleData()
      setActionMsg({ type: 'success', text: res.message })
      await reload()
    } catch (err) {
      setActionMsg({ type: 'error', text: extractApiError(err) })
    } finally {
      setBusyDemo(false)
    }
  }

  const handleClear = async () => {
    setBusyDemo(true)
    setActionMsg(null)
    try {
      const res = await clearSampleData()
      setActionMsg({ type: 'success', text: res.message })
      await reload()
    } catch (err) {
      setActionMsg({ type: 'error', text: extractApiError(err) })
    } finally {
      setBusyDemo(false)
    }
  }

  const totals = data?.totals || {}
  const isEmpty = !loading && data && totals.total_observations === 0

  return (
    <div>
      {/* Header Actions */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 14, flexWrap: 'wrap', marginBottom: 18 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: '1.8rem' }}>Canopy Intelligence Center</h1>
          <p style={{ margin: '4px 0 0', color: '#52635B', fontSize: '0.88rem' }}>
            Live metrics aggregated directly from the EcoSage AI SQLite database.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          {totals.sample_data_count === 0 && (
            <button className="btn btn-outline btn-sm" onClick={handleSeed} disabled={busyDemo}>
              <FlaskConical size={14} />
              {busyDemo ? 'Loading…' : 'Load Labeled Sample Data'}
            </button>
          )}
          <button className="btn btn-outline btn-sm" onClick={reload} disabled={loading}>
            <RefreshCw size={14} />
            Refresh
          </button>
        </div>
      </div>

      {actionMsg && (
        <div
          className={`notice ${actionMsg.type === 'error' ? 'notice-error' : 'notice-forest'}`}
          style={{ marginBottom: 16 }}
        >
          {actionMsg.text}
        </div>
      )}

      {error && (
        <div className="notice notice-error" style={{ marginBottom: 18 }}>
          <AlertTriangle size={18} style={{ flexShrink: 0 }} />
          <div>{error}</div>
        </div>
      )}

      <SampleBanner
        sampleCount={totals.sample_data_count}
        onClear={handleClear}
        clearing={busyDemo}
      />

      {/* KPI Row */}
      <div className="grid-4" style={{ marginBottom: 20 }}>
        <StatCard
          label="Total Observations Analyzed"
          value={totals.total_observations}
          hint={`${totals.audio_count || 0} audio · ${totals.image_count || 0} image`}
          icon={Activity}
          tone="forest"
        />
        <StatCard
          label="Known Species Identified"
          value={totals.known_species}
          hint="Above confidence threshold & normal features"
          icon={CheckCircle2}
          tone="known"
        />
        <StatCard
          label="Potential Unknown / Review"
          value={totals.potential_unknown}
          hint="Flagged for scientific verification"
          icon={AlertTriangle}
          tone="gold"
        />
        <StatCard
          label="Environmental Noise"
          value={totals.environmental_noise}
          hint="Wind, rain, ambient, or low-energy signals"
          icon={VolumeX}
          tone="noise"
        />
      </div>

      {isEmpty ? (
        <EmptyState
          icon={Sparkles}
          title="No biodiversity observations yet"
          description="Upload a wildlife audio recording or camera-trap photograph to run real preprocessing, feature extraction, novelty detection, and populate this dashboard — or load clearly labeled sample records for a demo walkthrough."
          action={
            <div style={{ display: 'flex', justifyContent: 'center', gap: 12, flexWrap: 'wrap' }}>
              <Link to="/audio" className="btn btn-primary">
                <AudioLines size={16} /> Analyze Audio
              </Link>
              <Link to="/image" className="btn btn-outline">
                <Camera size={16} /> Analyze Image
              </Link>
              <button className="btn btn-gold" onClick={handleSeed} disabled={busyDemo}>
                <FlaskConical size={16} /> Load Labeled Samples
              </button>
            </div>
          }
        />
      ) : (
        <>
          {/* Charts Row 1 */}
          <div className="grid-asymmetric" style={{ marginBottom: 20 }}>
            <ChartCard
              title="Observation Activity (Last 7 Days)"
              subtitle="Daily audio vs. camera-trap image analyses"
            >
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={data?.activity_trend || []}>
                  <defs>
                    <linearGradient id="gradAudio" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#1D4938" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#1D4938" stopOpacity={0.02} />
                    </linearGradient>
                    <linearGradient id="gradImage" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#C5A66A" stopOpacity={0.4} />
                      <stop offset="95%" stopColor="#C5A66A" stopOpacity={0.03} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="date" tick={{ fontSize: 12, fill: '#52635B' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#52635B' }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Area type="monotone" dataKey="audio" name="Audio" stroke="#1D4938" strokeWidth={2} fill="url(#gradAudio)" />
                  <Area type="monotone" dataKey="image" name="Image" stroke="#C5A66A" strokeWidth={2} fill="url(#gradImage)" />
                </AreaChart>
              </ResponsiveContainer>
            </ChartCard>

            <ChartCard
              title="Audio vs. Image Breakdown"
              subtitle="Distribution by input modality"
            >
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={data?.modality_breakdown || []}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={58}
                    outerRadius={92}
                    paddingAngle={4}
                  >
                    {(data?.modality_breakdown || []).map((_e, idx) => (
                      <Cell key={idx} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                </PieChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          {/* Charts Row 2 */}
          <div className="grid-asymmetric" style={{ marginBottom: 20 }}>
            <ChartCard
              title="Predicted Species / Sound Distribution"
              subtitle="Top observed classification labels"
              height={300}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={data?.species_distribution || []}
                  layout="vertical"
                  margin={{ left: 10, right: 20 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11, fill: '#52635B' }} />
                  <YAxis type="category" dataKey="name" width={165} tick={{ fontSize: 11, fill: '#1D2923' }} />
                  <Tooltip formatter={(v) => [v, 'Observations']} />
                  <Bar dataKey="count" fill="#1D4938" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            {/* Latest Investigation Alerts */}
            <div className="card" style={{ display: 'flex', flexDirection: 'column' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
                <div>
                  <h3 style={{ margin: 0, fontSize: '1.1rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                    Investigation Alerts
                  </h3>
                  <p style={{ margin: '3px 0 0', fontSize: '0.78rem', color: '#788880' }}>
                    Pending unusual observations
                  </p>
                </div>
                <Link to="/investigations" style={{ fontSize: '0.8rem', fontWeight: 600, color: '#1D4938', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                  View all <ArrowRight size={13} />
                </Link>
              </div>

              {(data?.latest_alerts || []).length === 0 ? (
                <div style={{ margin: 'auto', textAlign: 'center', padding: 24, color: '#788880', fontSize: '0.86rem' }}>
                  No pending investigation alerts.
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {data.latest_alerts.map((obs) => (
                    <div
                      key={obs.id}
                      style={{
                        padding: '11px 13px',
                        borderRadius: 10,
                        background: '#faf9f4',
                        border: '1px solid #ECEAE0',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'flex-start' }}>
                        <div style={{ fontWeight: 600, fontSize: '0.86rem', color: '#102B23' }}>
                          {obs.predicted_species}
                        </div>
                        {obs.is_sample_data && <span className="badge badge-sample">SAMPLE</span>}
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 6, flexWrap: 'wrap' }}>
                        <StatusBadge status={obs.classification_status} />
                        <span className="tabular" style={{ fontSize: '0.74rem', color: '#52635B' }}>
                          Conf: {formatPct(obs.confidence)}
                        </span>
                        {obs.cluster_id && <span className="badge badge-cluster">{obs.cluster_id}</span>}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Recent Discoveries Table */}
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <div>
                <h3 style={{ margin: 0, fontSize: '1.1rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                  Recent Observations
                </h3>
                <p style={{ margin: '3px 0 0', fontSize: '0.78rem', color: '#788880' }}>
                  Most recent audio and camera-trap records stored in database
                </p>
              </div>
              <Link to="/history" className="btn btn-outline btn-sm">
                Full History <ArrowRight size={13} />
              </Link>
            </div>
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
                  </tr>
                </thead>
                <tbody>
                  {(data?.recent_discoveries || []).map((obs) => (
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
                        {obs.is_sample_data && (
                          <span className="badge badge-sample" style={{ marginLeft: 8 }}>SAMPLE</span>
                        )}
                      </td>
                      <td><StatusBadge status={obs.classification_status} /></td>
                      <td className="tabular">{formatPct(obs.confidence)}</td>
                      <td className="tabular">{Number(obs.novelty_score || 0).toFixed(2)}</td>
                      <td>
                        {obs.cluster_id ? <span className="badge badge-cluster">{obs.cluster_id}</span> : '—'}
                      </td>
                      <td style={{ color: '#788880', fontSize: '0.8rem' }}>{formatDateTime(obs.timestamp)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

