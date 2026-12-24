import React from 'react'
import { BarChart3, Trees, Compass, Sparkles, Activity } from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  PieChart,
  Pie,
  Cell,
  Legend,
  LineChart,
  Line,
} from 'recharts'
import StatCard from '../components/dashboard/StatCard'
import ChartCard from '../components/charts/ChartCard'
import SampleBanner from '../components/common/SampleBanner'
import EmptyState from '../components/common/EmptyState'
import { useAsyncData } from '../hooks/useAsyncData'
import { getBiodiversityAnalytics } from '../services/api'
import { formatPct } from '../utils/format'

const COLORS = ['#1D4938', '#C5A66A', '#79A987', '#5E7C86', '#9E2A2B', '#A39B85']

export default function Biodiversity() {
  const { data, loading, error } = useAsyncData(getBiodiversityAnalytics, [])
  const m = data?.metrics || {}
  const empty = !loading && data && data.total_observations === 0

  return (
    <div>
      <div style={{ marginBottom: 18 }}>
        <h1 style={{ margin: 0, fontSize: '1.8rem' }}>Biodiversity Analytics</h1>
        <p style={{ margin: '4px 0 0', color: '#52635B', fontSize: '0.88rem' }}>
          Ecological distribution, habitat richness, and temporal activity patterns calculated strictly from stored records.
        </p>
      </div>

      {error && <div className="notice notice-error" style={{ marginBottom: 18 }}>{error}</div>}
      <SampleBanner sampleCount={data?.sample_data_count} />

      <div className="grid-4" style={{ marginBottom: 20 }}>
        <StatCard label="Unique Predicted Labels" value={m.unique_labels ?? 0} hint="Distinct species/sound classes" icon={Trees} tone="forest" />
        <StatCard label="Shannon Diversity Est. (H′)" value={Number(m.shannon_diversity_estimate || 0).toFixed(2)} hint="Non-noise labels only" icon={Compass} tone="known" />
        <StatCard label="Avg. Model Confidence" value={formatPct(m.avg_confidence || 0)} hint="Across all observations" icon={Activity} tone="noise" />
        <StatCard label="Avg. Novelty Score" value={Number(m.avg_novelty_score || 0).toFixed(2)} hint="Higher = more unfamiliar signals" icon={Sparkles} tone="gold" />
      </div>

      {empty ? (
        <EmptyState
          icon={BarChart3}
          title="No ecological analytics data yet"
          description="Analyze wildlife recordings or images (or load labeled sample records from the Dashboard) to generate biodiversity distributions and temporal trends."
        />
      ) : (
        <>
          <div className="grid-2" style={{ marginBottom: 20 }}>
            <ChartCard title="Known vs. Unknown Classification" subtitle="Breakdown by verification status">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie data={data?.known_vs_unknown || []} dataKey="value" nameKey="name" innerRadius={56} outerRadius={92} paddingAngle={3}>
                    {(data?.known_vs_unknown || []).map((_e, i) => (
                      <Cell key={i} fill={COLORS[i % COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                </PieChart>
              </ResponsiveContainer>
            </ChartCard>

            <ChartCard title="Habitat Distribution" subtitle="Observation counts across habitats">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data?.habitat_distribution || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#52635B' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#52635B' }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#79A987" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          <div className="grid-2" style={{ marginBottom: 20 }}>
            <ChartCard title="Temporal Observation Trends" subtitle="Audio, image, known & unknown over time">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data?.temporal_trends || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#52635B' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#52635B' }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="known" name="Known" stroke="#1D4938" strokeWidth={2.2} />
                  <Line type="monotone" dataKey="unknown" name="Unknown / Review" stroke="#C5A66A" strokeWidth={2.2} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>

            <ChartCard title="Species Category Distribution" subtitle="Broad taxonomic / signal classes">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data?.category_distribution || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#52635B' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#52635B' }} />
                  <Tooltip />
                  <Bar dataKey="value" fill="#1D4938" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>

          <div className="grid-asymmetric">
            <ChartCard title="Circadian / Hourly Activity Pattern" subtitle="Observation timestamps by hour (UTC)">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data?.hourly_activity || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE0" />
                  <XAxis dataKey="hour" interval={2} tick={{ fontSize: 10, fill: '#52635B' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#52635B' }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#C5A66A" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            <div className="card">
              <h3 style={{ margin: '0 0 12px', fontSize: '1.1rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                Ecological Insights
              </h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {(data?.ecological_insights || []).map((line, i) => (
                  <div key={i} className="notice notice-forest" style={{ fontSize: '0.84rem' }}>
                    {line}
                  </div>
                ))}
              </div>
              <p style={{ margin: '14px 0 0', fontSize: '0.75rem', color: '#788880' }}>
                Note: Shannon diversity index is computed over model-predicted labels excluding noise. It is an
                operational estimate — not a substitute for formal transect biodiversity surveys.
              </p>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

