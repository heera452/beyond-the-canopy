import React, { useEffect, useMemo, useState } from 'react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  Cell,
} from 'recharts'
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Download,
  EyeOff,
  GitBranch,
  Layers,
  MapPin,
  Radar,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  TrendingDown,
} from 'lucide-react'
import StatCard from '../components/dashboard/StatCard'
import ChartCard from '../components/charts/ChartCard'
import EmptyState from '../components/common/EmptyState'
import {
  extractApiError,
  getGhostChanges,
  getGhostDataQuality,
  getGhostExportUrl,
  getGhostInventory,
  getGhostOccupancy,
  getGhostOptimize,
  getGhostOverview,
  getGhostRegions,
  getGhostUncertainty,
  postGhostOptimize,
  recomputeGhostPipeline,
} from '../services/api'

const TABS = [
  { id: 'overview', label: 'Overview & Paradox', icon: Radar },
  { id: 'occupancy', label: 'Occupancy & Bias', icon: TrendingDown },
  { id: 'uncertainty', label: 'Uncertainty & Ghosts', icon: EyeOff },
  { id: 'optimize', label: 'Field Optimization', icon: MapPin },
  { id: 'datasets', label: 'Datasets & Quality', icon: Database },
]

const REGION_COLORS = {
  CENTRAL: '#9E2A2B',
  NORTH: '#C5A66A',
  SOUTH: '#1D5E3A',
}

const STATUS_BADGE = {
  genuine_decline: { label: 'Genuine Decline', cls: 'badge-review' },
  probable_decline: { label: 'Probable Decline', cls: 'badge-unknown' },
  genuine_increase: { label: 'Genuine Increase', cls: 'badge-known' },
  probable_increase: { label: 'Probable Increase', cls: 'badge-known' },
  detection_artifact: { label: 'Detection Artifact', cls: 'badge-noise' },
  stable_uncertain: { label: 'Stable / Uncertain', cls: 'badge-ambiguous' },
}

const pct = (v, d = 1) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(d)}%`)
const pp = (v, d = 1) => (v === null || v === undefined ? '—' : `${v >= 0 ? '+' : ''}${Number(v).toFixed(d)} pp`)

export default function GhostPopulation() {
  const [activeTab, setActiveTab] = useState('overview')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [recomputing, setRecomputing] = useState(false)

  const [overview, setOverview] = useState(null)
  const [inventory, setInventory] = useState(null)
  const [quality, setQuality] = useState(null)
  const [occupancy, setOccupancy] = useState(null)
  const [changes, setChanges] = useState(null)
  const [uncertainty, setUncertainty] = useState(null)
  const [regions, setRegions] = useState(null)
  const [optResult, setOptResult] = useState(null)

  // Interactive filters
  const [selectedSpecies, setSelectedSpecies] = useState('SP01')
  const [regionFilter, setRegionFilter] = useState('ALL')
  const [optLoading, setOptLoading] = useState(false)
  const [optError, setOptError] = useState(null)
  const [optParams, setOptParams] = useState({
    budget: 30,
    min_per_region: 2,
    split_filter: 'all',
    weight_loss: 0.3,
    weight_uncertainty: 0.25,
    weight_ghost: 0.15,
    weight_habitat: 0.1,
    weight_fp: 0.1,
    weight_blind: 0.1,
  })

  const loadAll = async () => {
    setLoading(true)
    setError(null)
    try {
      const [ov, inv, dq, occ, ch, unc, reg, opt] = await Promise.all([
        getGhostOverview(),
        getGhostInventory(),
        getGhostDataQuality(),
        getGhostOccupancy(),
        getGhostChanges(),
        getGhostUncertainty(),
        getGhostRegions(),
        getGhostOptimize({ budget: 30, min_per_region: 2, split_filter: 'all' }),
      ])
      setOverview(ov)
      setInventory(inv)
      setQuality(dq)
      setOccupancy(occ)
      setChanges(ch)
      setUncertainty(unc)
      setRegions(reg)
      setOptResult(opt)
    } catch (err) {
      setError(extractApiError(err))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadAll()
  }, [])

  const handleRecompute = async () => {
    setRecomputing(true)
    setError(null)
    try {
      await recomputeGhostPipeline()
      await loadAll()
    } catch (err) {
      setError(extractApiError(err))
    } finally {
      setRecomputing(false)
    }
  }

  const runOptimizer = async (paramsOverride) => {
    const payload = paramsOverride || optParams
    setOptLoading(true)
    setOptError(null)
    try {
      const res = await postGhostOptimize(payload)
      setOptResult(res)
    } catch (err) {
      setOptError(extractApiError(err))
    } finally {
      setOptLoading(false)
    }
  }

  // Derived chart series
  const regionParadoxData = useMemo(() => {
    if (!regions?.regional_priorities) return []
    return regions.regional_priorities.map((r) => ({
      region: r.region,
      'Naive Rel. Change (%)': r.naive_rel_pct,
      'Corrected Occ. Shift (pp)': r.occ_delta_pp,
      'CAL Ground Truth (pp)': r.cal_true_delta_pp,
      'BLIND Predicted (pp)': r.blind_occ_delta_pp,
    }))
  }, [regions])

  const regionWaveSeries = useMemo(() => {
    if (!regions?.region_wave) return []
    const byWave = {}
    regions.region_wave.forEach((r) => {
      if (!byWave[r.wave]) byWave[r.wave] = { wave: r.wave }
      byWave[r.wave][`${r.region} (Corrected %)`] = Number((r.corrected_occupancy * 100).toFixed(1))
      byWave[r.wave][`${r.region} (Naive %)`] = Number((r.naive_detection_rate * 100).toFixed(1))
    })
    return ['W0', 'W1', 'W2', 'W3'].map((w) => byWave[w]).filter(Boolean)
  }, [regions])

  const speciesWaveSeries = useMemo(() => {
    if (!occupancy?.species_wave) return []
    return occupancy.species_wave
      .filter((r) => r.species_id === selectedSpecies)
      .sort((a, b) => a.wave.localeCompare(b.wave))
      .map((r) => ({
        wave: r.wave,
        'Corrected Occupancy (%)': Number((r.corrected_occupancy * 100).toFixed(1)),
        '95% CI Low (%)': Number((r.ci_low * 100).toFixed(1)),
        '95% CI High (%)': Number((r.ci_high * 100).toFixed(1)),
        'Naive Detection (%)': Number((r.naive_detection_rate * 100).toFixed(1)),
        'CAL True Occ. (%)': Number((r.cal_true_occupancy * 100).toFixed(1)),
        'BLIND Predicted (%)': Number((r.blind_corrected_occupancy * 100).toFixed(1)),
      }))
  }, [occupancy, selectedSpecies])

  const speciesIds = useMemo(() => {
    if (!changes?.species_trends) return []
    return [...changes.species_trends].map((s) => s.species_id).sort()
  }, [changes])

  const firmwareChartData = useMemo(() => {
    if (!occupancy?.detection_diagnostics?.by_firmware) return []
    return occupancy.detection_diagnostics.by_firmware.map((f) => ({
      firmware: `Firmware ${f.firmware}`,
      'True Positive p11 (%)': Number((f.observed_p11 * 100).toFixed(1)),
      'Model p11 (%)': Number((f.predicted_p11 * 100).toFixed(1)),
      'False Positive p10 (%)': Number((f.observed_p10_fpr * 100).toFixed(1)),
      'Model p10 (%)': Number((f.predicted_p10_fpr * 100).toFixed(1)),
    }))
  }, [occupancy])

  const filteredGhostCases = useMemo(() => {
    if (!changes?.ghost_cases) return []
    if (regionFilter === 'ALL') return changes.ghost_cases
    return changes.ghost_cases.filter((g) => g.region === regionFilter)
  }, [changes, regionFilter])

  const filteredFpCases = useMemo(() => {
    if (!changes?.false_positive_cases) return []
    if (regionFilter === 'ALL') return changes.false_positive_cases
    return changes.false_positive_cases.filter((g) => g.region === regionFilter)
  }, [changes, regionFilter])

  if (loading) {
    return (
      <div className="card" style={{ padding: 48, textAlign: 'center' }}>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 10, color: '#1D4938', fontWeight: 600 }}>
          <span className="spinner" style={{ borderColor: 'rgba(29,73,56,0.2)', borderTopColor: '#1D4938' }} />
          Loading Mission 02 occupancy model, uncertainty estimates & MILP optimization…
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="notice notice-error" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
        <button className="btn btn-outline btn-sm" onClick={loadAll}>
          Retry
        </button>
      </div>
    )
  }

  if (!overview) {
    return (
      <EmptyState
        icon={Radar}
        title="No Mission 02 results available"
        description="Run the offline Ghost Population pipeline to analyze all six CSV datasets."
        action={
          <button className="btn btn-primary" onClick={handleRecompute}>
            Run Pipeline
          </button>
        }
      />
    )
  }

  const m = overview.selected_metrics
  const u = overview.uncertainty_headline
  const invSum = overview.inventory_summary
  const modelMap = Object.fromEntries(
    (occupancy?.cv_metrics?.models_comparison || []).map((row) => [row.key, row])
  )
  const naiveMaePp = modelMap.naive_any ? (modelMap.naive_any.region_trend_mae * 100).toFixed(2) : '—'
  const noFpMaePp = modelMap.mackenzie_nofp ? (modelMap.mackenzie_nofp.region_trend_mae * 100).toFixed(2) : '—'

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Mission Header */}
      <div
        className="card"
        style={{
          background: 'linear-gradient(135deg, #102B23 0%, #1D4938 72%, #285C47 100%)',
          color: '#F5F3E9',
          border: 'none',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 16,
        }}
      >
        <div style={{ maxWidth: 760 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6, flexWrap: 'wrap' }}>
            <span className="badge" style={{ background: 'rgba(197,166,106,0.22)', color: '#F5E5C0' }}>
              MISSION 02 · THE GHOST POPULATION
            </span>
            <span className="badge" style={{ background: 'rgba(121,169,135,0.25)', color: '#E3F1E7' }}>
              <ShieldCheck size={12} /> Strict CAL/BLIND Separation
            </span>
            <span className="badge" style={{ background: 'rgba(255,255,255,0.14)', color: '#F5F3E9' }}>
              Offline Engine
            </span>
          </div>
          <h2 style={{ margin: '4px 0 6px', color: '#FFFFFF', fontSize: '1.45rem' }}>
            Are species disappearing, or just becoming harder to detect?
          </h2>
          <p style={{ margin: 0, fontSize: '0.86rem', color: 'rgba(245,243,233,0.82)', lineHeight: 1.55 }}>
            Hierarchical false-positive occupancy modeling (Royle-Link extension of{' '}
            <em>Y ~ Bernoulli(Z × p)</em>) trained exclusively on {invSum.cal_sites} CAL sites and evaluated
            independently on {invSum.blind_sites} BLIND sites, correcting effort collapse, noise, obstruction,
            and Firmware F2 false-positive shifts.
          </p>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <a href={getGhostExportUrl('selected_csv')} className="btn btn-gold btn-sm">
            <Download size={14} /> Selected Sites CSV
          </a>
          <a href={getGhostExportUrl('json')} className="btn btn-ghost-light btn-sm">
            <Download size={14} /> Export JSON
          </a>
          <button
            className="btn btn-ghost-light btn-sm"
            onClick={handleRecompute}
            disabled={recomputing}
          >
            <RefreshCw size={14} /> {recomputing ? 'Recomputing…' : 'Recompute'}
          </button>
        </div>
      </div>

      {/* Tabs */}
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        {TABS.map(({ id, label, icon: Icon }) => {
          const active = activeTab === id
          return (
            <button
              key={id}
              className={`btn btn-sm ${active ? 'btn-primary' : 'btn-outline'}`}
              onClick={() => setActiveTab(id)}
            >
              <Icon size={14} /> {label}
            </button>
          )
        })}
      </div>

      {/* ==================== TAB 1: OVERVIEW & PARADOX ==================== */}
      {activeTab === 'overview' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="grid-4">
            <StatCard
              label="CAL GroupKFold ROC-AUC"
              value={m.roc_auc.toFixed(3)}
              hint={`Brier ${m.brier_score.toFixed(3)} · ECE ${m.ece.toFixed(3)} (60 CAL sites)`}
              icon={ShieldCheck}
              tone="known"
            />
            <StatCard
              label="Region Trend MAE"
              value={pp(m.region_trend_mae * 100, 2).replace('+', '')}
              hint={`vs ${naiveMaePp} pp naive & ${noFpMaePp} pp no-FP baseline`}
              icon={TrendingDown}
              tone="forest"
            />
            <StatCard
              label="Ghost Presences Detected"
              value={u.ghost_missed_present_count}
              hint={`${u.likely_false_positive_count} likely false-positive alerts flagged`}
              icon={EyeOff}
              tone="gold"
            />
            <StatCard
              label="Audit Budget Utilized"
              value={`${optResult?.total_budget_used ?? 0} / ${optResult?.budget ?? 30}`}
              hint={`${optResult?.total_sites_selected ?? 0} optimal sites · ≥2 per region`}
              icon={MapPin}
              tone="noise"
            />
          </div>

          <div className="grid-asymmetric">
            <ChartCard
              title="The Paradox Resolved: Naive Detections vs. Corrected Occupancy"
              subtitle="W0 → W3 change comparing misleading raw detections against bias-corrected occupancy (pp)"
              height={310}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={regionParadoxData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="region" tick={{ fontSize: 12, fill: '#1D2923' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#52635B' }} unit="" />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <ReferenceLine y={0} stroke="#52635B" />
                  <Bar dataKey="Naive Rel. Change (%)" fill="#788880" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Corrected Occ. Shift (pp)" fill="#1D4938" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="CAL Ground Truth (pp)" fill="#79A987" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="BLIND Predicted (pp)" fill="#C5A66A" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            <ChartCard
              title="Bias-Corrected Regional Occupancy by Wave"
              subtitle="Mean probability of species presence P(Z=1 | data) across W0–W3"
              height={310}
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={regionWaveSeries} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="wave" tick={{ fontSize: 12 }} />
                  <YAxis domain={[35, 62]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="CENTRAL (Corrected %)" stroke="#9E2A2B" strokeWidth={2.5} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="NORTH (Corrected %)" stroke="#C5A66A" strokeWidth={2.5} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="SOUTH (Corrected %)" stroke="#1D5E3A" strokeWidth={2.5} dot={{ r: 4 }} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          {/* Regional Ecological Risk Rankings */}
          <div className="card">
            <h3 style={{ margin: '0 0 14px', fontSize: '1.1rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
              Regional Ecological Risk Rankings & High-Priority Investigation Regions
            </h3>
            <div className="grid-3">
              {regions?.regional_priorities?.map((r) => (
                <div
                  key={r.region}
                  style={{
                    border: `1px solid ${r.rank === 1 ? '#e9bbb7' : '#ECEAE0'}`,
                    borderTop: `4px solid ${REGION_COLORS[r.region] || '#1D4938'}`,
                    borderRadius: 12,
                    padding: 16,
                    background: '#FCFBF7',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 10,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div>
                      <span style={{ fontSize: '0.72rem', fontWeight: 700, color: '#788880' }}>RANK #{r.rank}</span>
                      <div style={{ fontSize: '1.15rem', fontWeight: 700, color: '#102B23' }}>{r.region}</div>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      <div style={{ fontSize: '0.68rem', textTransform: 'uppercase', color: '#788880', fontWeight: 600 }}>Risk Score</div>
                      <div className="tabular" style={{ fontSize: '1.45rem', fontWeight: 700, color: REGION_COLORS[r.region] }}>
                        {r.risk_score}
                      </div>
                    </div>
                  </div>
                  <span
                    className={`badge ${
                      r.bias_category === 'genuine_ecological_decline'
                        ? 'badge-review'
                        : r.bias_category === 'false_boom_firmware_bias'
                        ? 'badge-known'
                        : 'badge-unknown'
                    }`}
                  >
                    {r.bias_label}
                  </span>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, fontSize: '0.8rem' }}>
                    <div><strong>Naive:</strong> {r.naive_rel_pct >= 0 ? '+' : ''}{r.naive_rel_pct}%</div>
                    <div><strong>Corrected:</strong> {pp(r.occ_delta_pp)}</div>
                    <div><strong>Effort Δ:</strong> {r.effort_rel_pct >= 0 ? '+' : ''}{r.effort_rel_pct}%</div>
                    <div><strong>W3 F2 Share:</strong> {pct(r.f2_share_w3, 0)}</div>
                    <div><strong>Canopy Δ:</strong> {r.canopy_delta >= 0 ? '+' : ''}{r.canopy_delta}</div>
                    <div><strong>Ghost Misses:</strong> {r.ghost_missed_count}</div>
                  </div>
                  <p style={{ margin: 0, fontSize: '0.8rem', color: '#52635B', lineHeight: 1.45 }}>
                    {r.explanation}
                  </p>
                  <div style={{ fontSize: '0.75rem', color: '#1D4938', fontWeight: 600 }}>
                    Top Declining:{' '}
                    {r.top_declining_species.map((s) => `${s.species_id} (${pp(s.delta_pp)})`).join(', ')}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ==================== TAB 2: OCCUPANCY & BIAS ==================== */}
      {activeTab === 'occupancy' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="grid-asymmetric">
            <ChartCard
              title={`Species Presence Probability Trajectory: ${selectedSpecies}`}
              subtitle="Corrected posterior occupancy vs. naive detection rate across survey waves (with CAL true & BLIND predicted)"
              height={320}
              right={
                <select
                  className="field-select"
                  style={{ width: 130 }}
                  value={selectedSpecies}
                  onChange={(e) => setSelectedSpecies(e.target.value)}
                >
                  {speciesIds.map((sp) => (
                    <option key={sp} value={sp}>{sp}</option>
                  ))}
                </select>
              }
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={speciesWaveSeries} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="wave" />
                  <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="Corrected Occupancy (%)" stroke="#1D4938" strokeWidth={3} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="CAL True Occ. (%)" stroke="#79A987" strokeWidth={2} strokeDasharray="5 4" />
                  <Line type="monotone" dataKey="BLIND Predicted (%)" stroke="#C5A66A" strokeWidth={2} />
                  <Line type="monotone" dataKey="Naive Detection (%)" stroke="#9E2A2B" strokeWidth={2} strokeDasharray="2 3" />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>

            <ChartCard
              title="Detector Reliability Shift: Firmware F1 vs. F2"
              subtitle="Firmware F2 boosts sensitivity slightly but more than doubles false-positive rate (p10)"
              height={320}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={firmwareChartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="firmware" />
                  <YAxis unit="%" tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="True Positive p11 (%)" fill="#1D4938" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Model p11 (%)" fill="#79A987" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="False Positive p10 (%)" fill="#9E2A2B" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Model p10 (%)" fill="#C5A66A" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          {/* Species Genuine Loss vs Detection Bias Table */}
          <div className="card">
            <h3 style={{ margin: '0 0 6px', fontSize: '1.1rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
              Genuine Ecological Loss vs. Detection-Bias Analysis (All 10 Species)
            </h3>
            <p style={{ margin: '0 0 14px', fontSize: '0.8rem', color: '#788880' }}>
              Non-detection never implies extinction (`extinct_flag = false` for all species). 95% CIs derive from site-cluster bootstrap.
            </p>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Species</th>
                    <th>Guild</th>
                    <th>Wt</th>
                    <th>W0 Occ.</th>
                    <th>W3 Occ.</th>
                    <th>Corrected Δ (95% CI)</th>
                    <th>CAL True Δ</th>
                    <th>BLIND Δ</th>
                    <th>Naive Rel. Δ</th>
                    <th>P(Decline)</th>
                    <th>Classification</th>
                    <th>Ghost Misses</th>
                  </tr>
                </thead>
                <tbody>
                  {changes?.species_trends?.map((s) => {
                    const sb = STATUS_BADGE[s.status] || { label: s.status, cls: 'badge-ambiguous' }
                    return (
                      <tr key={s.species_id} style={{ cursor: 'pointer' }} onClick={() => setSelectedSpecies(s.species_id)}>
                        <td><strong>{s.species_id}</strong></td>
                        <td style={{ textTransform: 'capitalize' }}>{s.guild.replace('_', ' ')}</td>
                        <td className="tabular">{s.conservation_weight}</td>
                        <td className="tabular">{pct(s.occ_w0)}</td>
                        <td className="tabular">{pct(s.occ_w3)}</td>
                        <td className="tabular">
                          <strong>{pp(s.occ_delta_pp)}</strong>
                          <div style={{ fontSize: '0.72rem', color: '#788880' }}>
                            [{(s.ci_low * 100).toFixed(1)}, {(s.ci_high * 100).toFixed(1)}]
                          </div>
                        </td>
                        <td className="tabular">{pp(s.cal_true_delta * 100)}</td>
                        <td className="tabular">{pp(s.blind_occ_delta * 100)}</td>
                        <td className="tabular">{s.naive_rel_pct >= 0 ? '+' : ''}{s.naive_rel_pct}%</td>
                        <td className="tabular">{pct(s.prob_decline, 0)}</td>
                        <td><span className={`badge ${sb.cls}`}>{sb.label}</span></td>
                        <td className="tabular">{s.ghost_missed_count}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Model Validation Benchmark Table */}
          <div className="card">
            <h3 style={{ margin: '0 0 6px', fontSize: '1.1rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
              5-Fold Site-Grouped Cross-Validation Benchmark (CAL Sites Only)
            </h3>
            <p style={{ margin: '0 0 12px', fontSize: '0.8rem', color: '#788880' }}>
              Selected model: <strong>{occupancy?.model_metadata?.selected_model}</strong> (correlation-damping λ ={' '}
              {occupancy?.model_metadata?.calibration_lambda}). Zero BLIND data touched during training or selection.
            </p>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>ROC-AUC</th>
                    <th>Brier Score ↓</th>
                    <th>Log-Loss ↓</th>
                    <th>ECE ↓</th>
                    <th>F1 Score</th>
                    <th>Species Trend MAE ↓</th>
                    <th>Region Trend MAE ↓</th>
                  </tr>
                </thead>
                <tbody>
                  {occupancy?.cv_metrics?.models_comparison?.map((row) => {
                    const isSelected = row.key === (occupancy?.cv_metrics?.selected_key || 'fp_calibrated')
                    return (
                      <tr key={row.key} style={isSelected ? { background: '#E6F0E8', fontWeight: 600 } : undefined}>
                        <td>
                          {row.model} {isSelected && <span className="badge badge-known" style={{ marginLeft: 6 }}>Selected</span>}
                        </td>
                        <td className="tabular">{row.roc_auc.toFixed(4)}</td>
                        <td className="tabular">{row.brier_score.toFixed(4)}</td>
                        <td className="tabular">{row.log_loss.toFixed(4)}</td>
                        <td className="tabular">{row.ece.toFixed(4)}</td>
                        <td className="tabular">{row.f1.toFixed(4)}</td>
                        <td className="tabular">{row.species_trend_mae.toFixed(4)}</td>
                        <td className="tabular">{row.region_trend_mae.toFixed(4)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ==================== TAB 3: UNCERTAINTY & GHOSTS ==================== */}
      {activeTab === 'uncertainty' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="grid-4">
            <StatCard
              label="Bootstrap Replicates"
              value={uncertainty?.bootstrap_replicates ?? 0}
              hint="Site-cluster resamples over 60 CAL sites"
              icon={Layers}
              tone="forest"
            />
            <StatCard
              label="Mean 95% CI Width"
              value={pct(uncertainty?.mean_ci_width)}
              hint={`CAL ${pct(uncertainty?.cal_mean_ci_width)} · BLIND ${pct(uncertainty?.blind_mean_ci_width)}`}
              icon={SlidersHorizontal}
              tone="noise"
            />
            <StatCard
              label="High-Uncertainty Cases"
              value={uncertainty?.high_uncertainty_count ?? 0}
              hint={`Sp×Wave 95% CI cov: ${pct(uncertainty?.cal_species_wave_95ci_coverage, 1)} · Reg×Wave: ${pct(uncertainty?.cal_region_wave_95ci_coverage, 1)}`}
              icon={AlertTriangle}
              tone="gold"
            />
            <StatCard
              label="Likely False Positives"
              value={uncertainty?.likely_false_positive_count ?? 0}
              hint={`CAL precision ${pct(uncertainty?.cal_fp_precision, 1)} · ghost precision ${pct(uncertainty?.cal_ghost_precision, 1)}`}
              icon={EyeOff}
              tone="review"
            />
          </div>

          <div className="grid-2">
            <ChartCard
              title="Posterior Uncertainty Distribution (Binary Entropy, bits)"
              subtitle="Entropy near 1.0 indicates maximum ambiguity (P(Z=1) ≈ 0.5) — highest field-audit information gain"
              height={290}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={uncertainty?.entropy_histogram || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="count_cal" name="CAL Sites" fill="#1D4938" stackId="a" />
                  <Bar dataKey="count_blind" name="BLIND Sites" fill="#C5A66A" stackId="a" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            <ChartCard
              title="Ghost Presences & False-Positive Alerts by Wave"
              subtitle="Effort drops in W2–W3 increase cryptic misses; Firmware F2 spikes false positives"
              height={290}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={uncertainty?.by_wave || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="wave" />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="ghost_missed_count" name="Likely Present but Undetected" fill="#1D4938" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="likely_fp_count" name="Likely False Positive" fill="#9E2A2B" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          <div className="notice notice-forest" style={{ justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap' }}>
            <span>Filter cryptic/false-positive records by region:</span>
            <select
              className="field-select"
              style={{ width: 160 }}
              value={regionFilter}
              onChange={(e) => setRegionFilter(e.target.value)}
            >
              <option value="ALL">All Regions</option>
              <option value="CENTRAL">CENTRAL</option>
              <option value="NORTH">NORTH</option>
              <option value="SOUTH">SOUTH</option>
            </select>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 style={{ margin: '0 0 10px', fontSize: '1.02rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Likely Present but Undetected (“Ghost” Cases)
              </h3>
              <div className="table-wrap" style={{ maxHeight: 360 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Site</th>
                      <th>Split</th>
                      <th>Species</th>
                      <th>Wave</th>
                      <th>P(Z=1)</th>
                      <th>Mean p11</th>
                      <th>Effort</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredGhostCases.slice(0, 20).map((g, idx) => (
                      <tr key={`${g.site_id}-${g.species_id}-${g.wave}-${idx}`}>
                        <td><strong>{g.site_id}</strong><div style={{ fontSize: '0.7rem', color: '#788880' }}>{g.region}</div></td>
                        <td><span className={`badge ${g.split === 'BLIND' ? 'badge-sample' : 'badge-cluster'}`}>{g.split}</span></td>
                        <td>{g.species_id}</td>
                        <td>{g.wave}</td>
                        <td className="tabular"><strong>{pct(g.occupancy_prob)}</strong></td>
                        <td className="tabular">{pct(g.mean_p11)}</td>
                        <td className="tabular">{Math.round(g.mean_active_minutes)}m</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <h3 style={{ margin: '0 0 10px', fontSize: '1.02rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Likely False-Positive Alerts (F2 Confounded)
              </h3>
              <div className="table-wrap" style={{ maxHeight: 360 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Site</th>
                      <th>Split</th>
                      <th>Species</th>
                      <th>Wave</th>
                      <th>P(Z=1)</th>
                      <th>Det.</th>
                      <th>F2 Share</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredFpCases.slice(0, 20).map((f, idx) => (
                      <tr key={`${f.site_id}-${f.species_id}-${f.wave}-${idx}`}>
                        <td><strong>{f.site_id}</strong><div style={{ fontSize: '0.7rem', color: '#788880' }}>{f.region}</div></td>
                        <td><span className={`badge ${f.split === 'BLIND' ? 'badge-sample' : 'badge-cluster'}`}>{f.split}</span></td>
                        <td>{f.species_id}</td>
                        <td>{f.wave}</td>
                        <td className="tabular" style={{ color: '#9E2A2B' }}><strong>{pct(f.occupancy_prob)}</strong></td>
                        <td className="tabular">{f.n_detections}/{f.n_valid_surveys}</td>
                        <td className="tabular">{pct(f.f2_fraction, 0)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ==================== TAB 4: FIELD OPTIMIZATION ==================== */}
      {activeTab === 'optimize' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          {/* Interactive Controls */}
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 10 }}>
              <div>
                <h3 style={{ margin: 0, fontSize: '1.1rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                  Interactive MILP Field-Verification Optimizer (HiGHS Exact Solver)
                </h3>
                <p style={{ margin: '2px 0 0', fontSize: '0.78rem', color: '#788880' }}>
                  Hard constraints: never exceed budget (default 30 resource units) and select at least K sites per region (default 2).
                </p>
              </div>
              <div style={{ display: 'flex', gap: 8 }}>
                <button
                  className="btn btn-outline btn-sm"
                  onClick={() => {
                    const reset = {
                      budget: 30,
                      min_per_region: 2,
                      split_filter: 'all',
                      weight_loss: 0.3,
                      weight_uncertainty: 0.25,
                      weight_ghost: 0.15,
                      weight_habitat: 0.1,
                      weight_fp: 0.1,
                      weight_blind: 0.1,
                    }
                    setOptParams(reset)
                    runOptimizer(reset)
                  }}
                >
                  Reset Defaults
                </button>
                <button className="btn btn-primary btn-sm" onClick={() => runOptimizer()} disabled={optLoading}>
                  {optLoading ? 'Solving MILP…' : 'Optimize Site Selection'}
                </button>
              </div>
            </div>

            <div className="grid-4" style={{ marginBottom: 12 }}>
              <div>
                <label className="field-label">Total Budget (Units)</label>
                <input
                  type="number"
                  min={1}
                  max={200}
                  className="field-input tabular"
                  value={optParams.budget}
                  onChange={(e) => setOptParams({ ...optParams, budget: Number(e.target.value) })}
                />
              </div>
              <div>
                <label className="field-label">Min Sites / Region</label>
                <input
                  type="number"
                  min={0}
                  max={20}
                  className="field-input tabular"
                  value={optParams.min_per_region}
                  onChange={(e) => setOptParams({ ...optParams, min_per_region: Number(e.target.value) })}
                />
              </div>
              <div>
                <label className="field-label">Candidate Pool</label>
                <select
                  className="field-select"
                  value={optParams.split_filter}
                  onChange={(e) => setOptParams({ ...optParams, split_filter: e.target.value })}
                >
                  <option value="all">All 120 Sites (CAL + BLIND)</option>
                  <option value="blind">BLIND Sites Only (60)</option>
                  <option value="cal">CAL Sites Only (60)</option>
                </select>
              </div>
              <div>
                <label className="field-label">BLIND Verification Weight ({optParams.weight_blind.toFixed(2)})</label>
                <input
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.05}
                  style={{ width: '100%' }}
                  value={optParams.weight_blind}
                  onChange={(e) => setOptParams({ ...optParams, weight_blind: Number(e.target.value) })}
                />
              </div>
            </div>

            <div className="grid-4">
              <div>
                <label className="field-label">Loss Weight ({optParams.weight_loss.toFixed(2)})</label>
                <input type="range" min={0} max={0.6} step={0.05} style={{ width: '100%' }} value={optParams.weight_loss} onChange={(e) => setOptParams({ ...optParams, weight_loss: Number(e.target.value) })} />
              </div>
              <div>
                <label className="field-label">Uncertainty Weight ({optParams.weight_uncertainty.toFixed(2)})</label>
                <input type="range" min={0} max={0.6} step={0.05} style={{ width: '100%' }} value={optParams.weight_uncertainty} onChange={(e) => setOptParams({ ...optParams, weight_uncertainty: Number(e.target.value) })} />
              </div>
              <div>
                <label className="field-label">Ghost Presence Weight ({optParams.weight_ghost.toFixed(2)})</label>
                <input type="range" min={0} max={0.6} step={0.05} style={{ width: '100%' }} value={optParams.weight_ghost} onChange={(e) => setOptParams({ ...optParams, weight_ghost: Number(e.target.value) })} />
              </div>
              <div>
                <label className="field-label">False-Positive Weight ({optParams.weight_fp.toFixed(2)})</label>
                <input type="range" min={0} max={0.6} step={0.05} style={{ width: '100%' }} value={optParams.weight_fp} onChange={(e) => setOptParams({ ...optParams, weight_fp: Number(e.target.value) })} />
              </div>
            </div>
          </div>

          {optError && (
            <div className="notice notice-error">
              <AlertTriangle size={18} /> <span>{optError}</span>
            </div>
          )}

          {optResult && !optResult.feasible && (
            <div className="notice notice-error">
              <AlertTriangle size={18} />
              <div>
                <strong>Infeasible Constraints Reported:</strong> {optResult.message}
              </div>
            </div>
          )}

          {optResult?.feasible && (
            <>
              {/* Budget Tracker */}
              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, flexWrap: 'wrap', gap: 10 }}>
                  <div>
                    <div style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', color: '#52635B' }}>
                      Resource Budget Tracker
                    </div>
                    <div className="tabular" style={{ fontSize: '1.5rem', fontWeight: 700, color: '#102B23' }}>
                      {optResult.total_budget_used} / {optResult.budget} Resource Units Used{' '}
                      <span style={{ fontSize: '0.9rem', fontWeight: 500, color: '#52635B' }}>
                        ({optResult.remaining_budget} remaining · {optResult.total_sites_selected} sites selected)
                      </span>
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <span className="badge badge-known">
                      <CheckCircle2 size={12} /> Budget ≤ {optResult.budget}
                    </span>
                    <span className="badge badge-known">
                      <CheckCircle2 size={12} /> ≥{optResult.min_per_region} Sites / Region
                    </span>
                    <span className="badge badge-sample">
                      {optResult.blind_sites_selected} BLIND · {optResult.cal_sites_selected} CAL
                    </span>
                  </div>
                </div>
                <div className="bar-track" style={{ height: 14 }}>
                  <div
                    className="bar-fill"
                    style={{
                      width: `${Math.min(100, optResult.budget_utilization_pct)}%`,
                      background: 'linear-gradient(90deg, #1D4938, #79A987)',
                    }}
                  />
                </div>
                <div className="grid-3" style={{ marginTop: 14 }}>
                  {optResult.regional_summary.map((rs) => (
                    <div key={rs.region} style={{ padding: 12, borderRadius: 10, background: '#FAF9F4', border: '1px solid #ECEAE0' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <strong>{rs.region}</strong>
                        <span className="badge badge-known">{rs.selected_count} sites</span>
                      </div>
                      <div style={{ fontSize: '0.78rem', color: '#52635B', marginTop: 4 }}>
                        Cost: <strong>{rs.cost_used} units</strong> · Score: <strong>{rs.total_priority_score}</strong>
                        <br />
                        BLIND: {rs.blind_count} · CAL: {rs.cal_count}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Selected Sites Table */}
              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                  <h3 style={{ margin: 0, fontSize: '1.08rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                    Optimal Selected Field-Verification Sites (Total Value: {optResult.total_priority_score})
                  </h3>
                  <a href={getGhostExportUrl('selected_csv')} className="btn btn-outline btn-sm">
                    <Download size={13} /> Download CSV
                  </a>
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Site ID</th>
                        <th>Region</th>
                        <th>Split</th>
                        <th>Cost</th>
                        <th>Priority</th>
                        <th>Val/Cost</th>
                        <th>Occ. Δ</th>
                        <th>Ghost</th>
                        <th>Reason for Selection</th>
                      </tr>
                    </thead>
                    <tbody>
                      {optResult.selected_sites.map((s) => (
                        <tr key={s.site_id}>
                          <td><strong>{s.site_id}</strong></td>
                          <td><span className="badge badge-cluster">{s.region}</span></td>
                          <td><span className={`badge ${s.split === 'BLIND' ? 'badge-sample' : 'badge-noise'}`}>{s.split}</span></td>
                          <td className="tabular"><strong>{s.audit_cost}</strong></td>
                          <td className="tabular">{s.priority_score.toFixed(2)}</td>
                          <td className="tabular">{s.value_per_cost.toFixed(1)}</td>
                          <td className="tabular" style={{ color: s.occ_delta_pp < -5 ? '#9E2A2B' : '#1D5E3A' }}>{pp(s.occ_delta_pp)}</td>
                          <td className="tabular">{s.ghost_missed_w3}</td>
                          <td style={{ fontSize: '0.78rem', color: '#52635B', maxWidth: 340 }}>{s.reason}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* ==================== TAB 5: DATASETS & QUALITY ==================== */}
      {activeTab === 'datasets' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="grid-4">
            <StatCard label="Raw CSV Datasets" value={inventory?.total_datasets ?? 0} hint="Original files kept immutable" icon={Database} tone="forest" />
            <StatCard label="Total Raw Rows" value={invSum.total_raw_rows.toLocaleString()} hint={`${invSum.total_duplicate_rows.toLocaleString()} exact duplicates removed`} icon={Layers} tone="noise" />
            <StatCard label="Missing Cells (Raw)" value={invSum.total_missing_cells.toLocaleString()} hint="Imputed with CAL-only medians" icon={AlertTriangle} tone="gold" />
            <StatCard label="CAL / BLIND Split" value={`${invSum.cal_sites} / ${invSum.blind_sites}`} hint="0 overlap · Zero label leakage" icon={ShieldCheck} tone="known" />
          </div>

          <div className="card">
            <h3 style={{ margin: '0 0 12px', fontSize: '1.08rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
              Six-Dataset Inventory (Immutable Raw Sources)
            </h3>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Filename</th>
                    <th>Raw Rows</th>
                    <th>Cols</th>
                    <th>Duplicates</th>
                    <th>Missing Cells</th>
                    <th>Completeness</th>
                    <th>Status</th>
                    <th>SHA-256 (prefix)</th>
                  </tr>
                </thead>
                <tbody>
                  {inventory?.datasets?.map((d) => (
                    <tr key={d.key}>
                      <td><strong>{d.filename}</strong></td>
                      <td className="tabular">{d.rows.toLocaleString()}</td>
                      <td className="tabular">{d.columns}</td>
                      <td className="tabular">{d.duplicate_rows.toLocaleString()}</td>
                      <td className="tabular">{d.total_missing_cells.toLocaleString()}</td>
                      <td className="tabular">{d.completeness_pct}%</td>
                      <td>
                        <span className={`badge ${d.status === 'clean' ? 'badge-known' : 'badge-unknown'}`}>
                          {d.status === 'clean' ? 'Clean' : `${d.issues.length} issue(s)`}
                        </span>
                      </td>
                      <td style={{ fontFamily: 'ui-monospace, monospace', fontSize: '0.72rem', color: '#788880' }}>
                        {d.sha256.slice(0, 12)}…
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 style={{ margin: '0 0 10px', fontSize: '1.02rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                <GitBranch size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                Cross-Dataset Relationships
              </h3>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Join</th>
                      <th>Key</th>
                      <th>Matched</th>
                      <th>Unmatched</th>
                    </tr>
                  </thead>
                  <tbody>
                    {inventory?.relationships?.map((rel, i) => (
                      <tr key={i}>
                        <td><strong>{rel.from_table}</strong> → {rel.to_table}</td>
                        <td><code>{rel.join_key}</code></td>
                        <td className="tabular">{rel.matched_keys.toLocaleString()}</td>
                        <td className="tabular">{rel.unmatched_keys}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <h3 style={{ margin: '0 0 10px', fontSize: '1.02rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Reproducible Cleaning & Transformation Log
              </h3>
              <div className="table-wrap" style={{ maxHeight: 320 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Step</th>
                      <th>Affected</th>
                      <th>Detail</th>
                    </tr>
                  </thead>
                  <tbody>
                    {quality?.cleaning_log?.map((entry, idx) => (
                      <tr key={idx}>
                        <td><strong>{entry.dataset}</strong></td>
                        <td><code>{entry.step}</code></td>
                        <td className="tabular">{entry.affected_records.toLocaleString()}</td>
                        <td style={{ fontSize: '0.77rem', color: '#52635B' }}>{entry.detail}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
