import React from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight,
  AudioLines,
  Camera,
  Sparkles,
  ShieldCheck,
  GitMerge,
  Microscope,
  Layers,
  Activity,
  ChevronRight,
} from 'lucide-react'
import EcoLogo from '../components/common/EcoLogo'

const FEATURES = [
  {
    icon: AudioLines,
    title: 'Bio-Acoustic Signal Analysis',
    desc: 'Extract MFCCs, spectral centroids, harmonic ratios, and mel-spectrograms using Librosa. Separates tonal biological vocalizations from broadband wind, rain, or ambient noise.',
  },
  {
    icon: Camera,
    title: 'Camera-Trap Vision Recognition',
    desc: 'Pretrained deep vision inference with OpenCV quality checks (blur, lighting, vegetation index) and edge-saliency region previews for rapid field triage.',
  },
  {
    icon: Sparkles,
    title: 'Unknown Species Discovery',
    desc: 'Confidence-threshold gating paired with Isolation Forest anomaly detection and DBSCAN/K-Means clustering to surface recurring Potential Unknown Biological Observations.',
  },
  {
    icon: GitMerge,
    title: 'Multimodal Evidence Fusion',
    desc: 'Confidence-aware fusion across audio, imagery, and optional ecological metadata — surfacing disagreements transparently without blindly assuming unrelated files match.',
  },
  {
    icon: ShieldCheck,
    title: 'Explainable AI Reports',
    desc: 'Every prediction documents which model ran, which features drove the output, why an observation was flagged, and what scientific verification should follow.',
  },
  {
    icon: Microscope,
    title: 'Investigation Workflow',
    desc: 'Prioritized triage queue where biologists inspect evidence, update review status, append scientific notes, and export structured CSV investigation reports.',
  },
]

const STEPS = [
  { num: '01', title: 'Ingest Field Evidence', desc: 'Upload wildlife audio (.wav, .mp3, .flac) or camera-trap imagery with optional habitat, location, and weather metadata.' },
  { num: '02', title: 'Preprocess & Classify', desc: 'Librosa and OpenCV extract real signal features while pretrained AST and ResNet-50 pipelines estimate class confidence.' },
  { num: '03', title: 'Detect Novelty & Cluster', desc: 'Isolation Forest and distance scoring isolate statistical anomalies; DBSCAN groups recurring unfamiliar patterns across events.' },
  { num: '04', title: 'Verify & Report', desc: 'Review explainable summaries in the investigation queue, annotate findings, and export scientific CSV reports.' },
]

export default function Landing() {
  return (
    <div style={{ background: '#F5F3E9', minHeight: '100vh' }}>
      {/* Hero Section */}
      <section className="landing-hero">
        <div className="hero-canopy-pattern" />

        {/* Decorative subtle canopy contour SVG */}
        <svg
          aria-hidden="true"
          viewBox="0 0 800 600"
          style={{
            position: 'absolute',
            right: '-60px',
            bottom: '-40px',
            width: '620px',
            opacity: 0.16,
            pointerEvents: 'none',
          }}
        >
          <path d="M120 600 C180 420 260 360 400 280 C540 200 640 140 760 20" stroke="#79A987" strokeWidth="1.5" fill="none" />
          <path d="M40 600 C160 460 300 400 450 310 C600 220 690 190 800 90" stroke="#C5A66A" strokeWidth="1.2" fill="none" />
          <circle cx="460" cy="240" r="140" stroke="#79A987" strokeWidth="1" fill="none" />
          <circle cx="460" cy="240" r="220" stroke="#79A987" strokeWidth="0.8" strokeDasharray="6 8" fill="none" />
          <circle cx="460" cy="240" r="56" stroke="#C5A66A" strokeWidth="1.2" fill="none" />
        </svg>

        {/* Nav */}
        <header
          style={{
            position: 'relative',
            zIndex: 2,
            maxWidth: 1240,
            width: '100%',
            margin: '0 auto',
            padding: '24px 28px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 16,
          }}
        >
          <EcoLogo size={36} light />
          <nav style={{ display: 'flex', alignItems: 'center', gap: 22, flexWrap: 'wrap' }}>
            <a href="#features" style={{ fontSize: '0.88rem', color: 'rgba(245,243,233,0.82)', fontWeight: 500 }}>
              Features
            </a>
            <a href="#how-it-works" style={{ fontSize: '0.88rem', color: 'rgba(245,243,233,0.82)', fontWeight: 500 }}>
              How It Works
            </a>
            <a href="#technology" style={{ fontSize: '0.88rem', color: 'rgba(245,243,233,0.82)', fontWeight: 500 }}>
              AI Stack
            </a>
            <Link to="/dashboard" className="btn btn-gold btn-sm">
              Open Dashboard <ArrowRight size={14} />
            </Link>
          </nav>
        </header>

        {/* Hero Copy */}
        <div
          style={{
            position: 'relative',
            zIndex: 2,
            maxWidth: 1240,
            width: '100%',
            margin: 'auto',
            padding: '48px 28px 92px',
          }}
        >
          <div style={{ maxWidth: 740 }}>
            <div
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 8,
                padding: '6px 14px',
                borderRadius: 999,
                background: 'rgba(121, 169, 135, 0.16)',
                border: '1px solid rgba(197, 166, 106, 0.38)',
                color: '#E7D4A6',
                fontSize: '0.76rem',
                fontWeight: 600,
                letterSpacing: '0.06em',
                textTransform: 'uppercase',
                marginBottom: 22,
              }}
            >
              <Activity size={13} /> Ooty Hacks 2026 · Mission 02
            </div>

            <h1
              className="font-display"
              style={{
                margin: '0 0 20px',
                fontSize: 'clamp(2.5rem, 5.2vw, 4.25rem)',
                lineHeight: 1.08,
                color: '#F5F3E9',
                fontWeight: 700,
              }}
            >
              Discover the Unknown.
              <br />
              <span style={{ color: '#C5A66A', fontStyle: 'italic' }}>Protect the Unseen.</span>
            </h1>

            <p
              style={{
                margin: '0 0 34px',
                fontSize: '1.08rem',
                lineHeight: 1.65,
                color: 'rgba(245, 243, 233, 0.82)',
                maxWidth: 620,
              }}
            >
              <strong style={{ color: '#F5F3E9' }}>EcoSage AI – Beyond the Canopy</strong> is a multimodal
              biodiversity intelligence platform combining bio-acoustic signal analysis, camera-trap vision,
              unsupervised novelty discovery, and explainable scientific workflows.
            </p>

            <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
              <Link to="/dashboard" className="btn btn-gold" style={{ padding: '13px 24px', fontSize: '0.95rem' }}>
                Get Started <ArrowRight size={17} />
              </Link>
              <a href="#features" className="btn btn-ghost-light" style={{ padding: '13px 24px', fontSize: '0.95rem' }}>
                Explore Features
              </a>
            </div>
          </div>

          {/* Transparent Platform Pillars */}
          <div
            className="grid-3"
            style={{
              marginTop: 58,
              paddingTop: 28,
              borderTop: '1px solid rgba(245,243,233,0.14)',
              maxWidth: 940,
            }}
          >
            <div>
              <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.1em', color: '#C5A66A', fontWeight: 700 }}>
                Dual-Modality AI
              </div>
              <div style={{ fontSize: '1.02rem', color: '#F5F3E9', fontWeight: 600, marginTop: 4 }}>
                Audio + Camera-Trap Vision
              </div>
              <div style={{ fontSize: '0.82rem', color: 'rgba(245,243,233,0.65)', marginTop: 2 }}>
                Librosa, OpenCV, AST &amp; ResNet-50 pipelines
              </div>
            </div>
            <div>
              <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.1em', color: '#C5A66A', fontWeight: 700 }}>
                Novelty Separation
              </div>
              <div style={{ fontSize: '1.02rem', color: '#F5F3E9', fontWeight: 600, marginTop: 4 }}>
                Isolation Forest + DBSCAN
              </div>
              <div style={{ fontSize: '0.82rem', color: 'rgba(245,243,233,0.65)', marginTop: 2 }}>
                Flags unfamiliar patterns without overclaiming
              </div>
            </div>
            <div>
              <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.1em', color: '#C5A66A', fontWeight: 700 }}>
                Scientific Rigor
              </div>
              <div style={{ fontSize: '1.02rem', color: '#F5F3E9', fontWeight: 600, marginTop: 4 }}>
                Explainable &amp; Transparent
              </div>
              <div style={{ fontSize: '0.82rem', color: 'rgba(245,243,233,0.65)', marginTop: 2 }}>
                No fabricated metrics or mock AI results
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Feature Overview */}
      <section id="features" style={{ maxWidth: 1240, margin: '0 auto', padding: '82px 28px' }}>
        <div style={{ maxWidth: 660, marginBottom: 42 }}>
          <div style={{ fontSize: '0.76rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em', color: '#1D4938', marginBottom: 10 }}>
            Platform Capabilities
          </div>
          <h2 style={{ margin: '0 0 12px', fontSize: 'clamp(1.9rem, 3vw, 2.5rem)' }}>
            Engineered for rigorous field ecology
          </h2>
          <p style={{ margin: 0, color: '#52635B', fontSize: '1rem' }}>
            Every module separates signal processing, species classification, statistical novelty detection,
            and expert scientific verification.
          </p>
        </div>

        <div className="grid-3">
          {FEATURES.map(({ icon: Icon, title, desc }) => (
            <div key={title} className="card card-hover" style={{ padding: 26 }}>
              <div
                style={{
                  width: 44,
                  height: 44,
                  borderRadius: 12,
                  background: '#E6F0E8',
                  color: '#1D4938',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginBottom: 16,
                }}
              >
                <Icon size={22} />
              </div>
              <h3 style={{ margin: '0 0 8px', fontSize: '1.12rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                {title}
              </h3>
              <p style={{ margin: 0, fontSize: '0.88rem', color: '#52635B', lineHeight: 1.58 }}>
                {desc}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* How It Works */}
      <section id="how-it-works" style={{ background: '#EAE6D5', padding: '78px 28px' }}>
        <div style={{ maxWidth: 1240, margin: '0 auto' }}>
          <div style={{ textAlign: 'center', maxWidth: 620, margin: '0 auto 48px' }}>
            <div style={{ fontSize: '0.76rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em', color: '#1D4938', marginBottom: 8 }}>
              End-to-End Pipeline
            </div>
            <h2 style={{ margin: 0, fontSize: 'clamp(1.8rem, 3vw, 2.35rem)' }}>How EcoSage AI Works</h2>
          </div>

          <div className="grid-4">
            {STEPS.map((s) => (
              <div key={s.num} className="card" style={{ position: 'relative', padding: 24 }}>
                <div
                  className="font-display tabular"
                  style={{ fontSize: '2.1rem', color: '#C5A66A', fontWeight: 700, lineHeight: 1, marginBottom: 14 }}
                >
                  {s.num}
                </div>
                <h3 style={{ margin: '0 0 8px', fontSize: '1.03rem', fontFamily: 'Inter, sans-serif', fontWeight: 700 }}>
                  {s.title}
                </h3>
                <p style={{ margin: 0, fontSize: '0.85rem', color: '#52635B', lineHeight: 1.55 }}>{s.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* AI Technology Section */}
      <section id="technology" style={{ maxWidth: 1240, margin: '0 auto', padding: '82px 28px' }}>
        <div className="grid-asymmetric" style={{ alignItems: 'center', gap: 36 }}>
          <div>
            <div style={{ fontSize: '0.76rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em', color: '#1D4938', marginBottom: 10 }}>
              Architecture &amp; Integrity
            </div>
            <h2 style={{ margin: '0 0 14px', fontSize: 'clamp(1.85rem, 3vw, 2.35rem)' }}>
              Honest AI that knows what it doesn&apos;t know
            </h2>
            <p style={{ color: '#52635B', fontSize: '0.96rem', lineHeight: 1.65, marginBottom: 18 }}>
              A low confidence score does not prove a new species exists. EcoSage AI flags unfamiliar signals as{' '}
              <strong>&ldquo;Potential Unknown Biological Observations&rdquo;</strong> until domain experts
              validate recordings against regional archives like BirdCLEF and iNaturalist.
            </p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              {[
                'FastAPI + SQLAlchemy ORM + SQLite for persistent real-time storage',
                'Librosa acoustic signal analysis + HuggingFace AST AudioSet-527 integration',
                'OpenCV visual descriptors + Torchvision ResNet-50 embeddings',
                'Scikit-learn Isolation Forest & DBSCAN/K-Means novelty discovery',
              ].map((line) => (
                <div key={line} style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: '0.9rem', color: '#1D2923' }}>
                  <Layers size={16} color="#1D4938" />
                  <span>{line}</span>
                </div>
              ))}
            </div>
            <div style={{ marginTop: 26, display: 'flex', gap: 12, flexWrap: 'wrap' }}>
              <Link to="/audio" className="btn btn-primary">
                Analyze Audio <ChevronRight size={16} />
              </Link>
              <Link to="/image" className="btn btn-outline">
                Analyze Image <ChevronRight size={16} />
              </Link>
            </div>
          </div>

          <div
            style={{
              background: '#102B23',
              color: '#F5F3E9',
              borderRadius: 20,
              padding: 28,
              boxShadow: '0 18px 42px rgba(16,43,35,0.2)',
            }}
          >
            <div style={{ fontSize: '0.72rem', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#C5A66A', fontWeight: 700, marginBottom: 14 }}>
              Classification Taxonomy
            </div>
            {[
              { label: 'Known Species', desc: 'High model confidence + normal feature distance', color: '#79A987' },
              { label: 'Potentially Unknown', desc: 'Low confidence or statistical feature anomaly', color: '#C5A66A' },
              { label: 'Requires Scientific Review', desc: 'High confidence yet unusual spectral/visual signature', color: '#E07A74' },
              { label: 'Ambiguous Observation', desc: 'Intermediate confidence or habitat-only match', color: '#B8B3A0' },
              { label: 'Environmental Noise', desc: 'Broadband wind, rain, water, static, or silence', color: '#7AA0AA' },
            ].map((item) => (
              <div
                key={item.label}
                style={{
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: 12,
                  padding: '12px 0',
                  borderBottom: '1px solid rgba(245,243,233,0.1)',
                }}
              >
                <span style={{ width: 10, height: 10, borderRadius: '50%', background: item.color, marginTop: 6, flexShrink: 0 }} />
                <div>
                  <div style={{ fontWeight: 600, fontSize: '0.92rem' }}>{item.label}</div>
                  <div style={{ fontSize: '0.8rem', color: 'rgba(245,243,233,0.68)' }}>{item.desc}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer style={{ background: '#102B23', color: 'rgba(245,243,233,0.72)', padding: '38px 28px' }}>
        <div
          style={{
            maxWidth: 1240,
            margin: '0 auto',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 20,
          }}
        >
          <EcoLogo size={30} light />
          <div style={{ fontSize: '0.82rem' }}>
            Multimodal AI for Biodiversity Discovery &amp; Unknown Species Recognition · Ooty Hacks 2026 Mission 02
          </div>
          <Link to="/dashboard" style={{ color: '#C5A66A', fontSize: '0.85rem', fontWeight: 600 }}>
            Launch Platform →
          </Link>
        </div>
      </footer>
    </div>
  )
}

