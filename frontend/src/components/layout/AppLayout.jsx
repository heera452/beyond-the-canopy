import React, { useEffect, useState } from 'react'
import { NavLink, Link, Outlet, useLocation } from 'react-router-dom'
import {
  LayoutDashboard,
  AudioLines,
  Camera,
  Sparkles,
  BarChart3,
  ClipboardCheck,
  History,
  Menu,
  X,
  ArrowUpRight,
  Radar,
} from 'lucide-react'
import EcoLogo from '../common/EcoLogo'
import { getHealth } from '../../services/api'

const NAV_PRIMARY = [
  { to: '/dashboard', label: 'Dashboard Overview', icon: LayoutDashboard },
  { to: '/audio', label: 'Audio Analysis', icon: AudioLines },
  { to: '/image', label: 'Image Analysis', icon: Camera },
]

const NAV_INTELLIGENCE = [
  { to: '/ghost', label: 'Ghost Population', icon: Radar },
  { to: '/discoveries', label: 'Unknown Discoveries', icon: Sparkles },
  { to: '/biodiversity', label: 'Biodiversity Analytics', icon: BarChart3 },
  { to: '/investigations', label: 'Investigations', icon: ClipboardCheck },
  { to: '/history', label: 'Observation History', icon: History },
]

const PAGE_TITLES = {
  '/dashboard': { title: 'Dashboard Overview', sub: 'Real-time biodiversity monitoring & novelty summary' },
  '/audio': { title: 'Bio-Acoustic Analysis', sub: 'Librosa spectral extraction & pretrained audio classification' },
  '/image': { title: 'Wildlife Image Analysis', sub: 'Camera-trap vision inference & saliency inspection' },
  '/ghost': { title: 'The Ghost Population (Mission 02)', sub: 'Sampling-bias correction, occupancy modeling & field-audit optimization' },
  '/discoveries': { title: 'Unknown Species Discovery', sub: 'Unsupervised clustering & novelty triage pipeline' },
  '/biodiversity': { title: 'Biodiversity Analytics', sub: 'Ecological richness, habitats & temporal distributions' },
  '/investigations': { title: 'Investigation & Reports', sub: 'Scientific verification workflow & CSV reporting' },
  '/history': { title: 'Observation History', sub: 'Searchable archive of audio & image analyses' },
}

export default function AppLayout() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [health, setHealth] = useState(null)
  const location = useLocation()

  useEffect(() => {
    setSidebarOpen(false)
  }, [location.pathname])

  useEffect(() => {
    let alive = true
    getHealth()
      .then((res) => { if (alive) setHealth(res) })
      .catch(() => { if (alive) setHealth({ status: 'offline' }) })
    return () => { alive = false }
  }, [location.pathname])

  const meta = PAGE_TITLES[location.pathname] || {
    title: 'EcoSage AI',
    sub: 'Beyond the Canopy',
  }

  return (
    <div className="app-shell">
      <div
        className={`sidebar-overlay ${sidebarOpen ? 'open' : ''}`}
        onClick={() => setSidebarOpen(false)}
      />

      <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '2px 6px' }}>
          <Link to="/">
            <EcoLogo size={34} light />
          </Link>
          <button
            className="mobile-menu-btn"
            style={{ background: 'transparent', borderColor: 'rgba(255,255,255,0.2)', color: '#F5F3E9' }}
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="sidebar-nav" aria-label="Main navigation">
          <div className="sidebar-section-label">Monitoring</div>
          {NAV_PRIMARY.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
            >
              <Icon size={18} />
              <span>{label}</span>
            </NavLink>
          ))}

          <div className="sidebar-section-label">Intelligence</div>
          {NAV_INTELLIGENCE.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
            >
              <Icon size={18} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
            <span
              style={{
                width: 8,
                height: 8,
                borderRadius: '50%',
                background: health?.status === 'ok' ? '#79A987' : '#C5A66A',
                display: 'inline-block',
              }}
            />
            <span style={{ color: '#F5F3E9', fontWeight: 600 }}>
              {health?.status === 'ok' ? 'API Connected' : health ? 'API Offline' : 'Checking API…'}
            </span>
          </div>
          {health?.status === 'ok' && (
            <div style={{ fontSize: '0.72rem', lineHeight: 1.5, color: 'rgba(245,243,233,0.62)' }}>
              Vision: {health.models?.vision?.loaded ? 'ResNet-50 Ready' : health.capabilities?.torchvision ? 'Lazy / Pending' : 'Fallback'}
              <br />
              Audio: {health.models?.audio?.loaded ? 'AST Ready' : health.capabilities?.librosa ? 'Librosa + AST/Fallback' : 'Limited'}
            </div>
          )}
          <Link
            to="/"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              marginTop: 10,
              color: '#C5A66A',
              fontSize: '0.75rem',
              fontWeight: 600,
            }}
          >
            Landing Page <ArrowUpRight size={13} />
          </Link>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 12, minWidth: 0 }}>
            <button
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={20} />
            </button>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 700, fontSize: '1.02rem', color: '#102B23', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {meta.title}
              </div>
              <div style={{ fontSize: '0.76rem', color: '#52635B', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {meta.sub}
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Link to="/audio" className="btn btn-outline btn-sm">
              <AudioLines size={14} /> Audio
            </Link>
            <Link to="/image" className="btn btn-primary btn-sm">
              <Camera size={14} /> Image
            </Link>
          </div>
        </header>

        <main className="page-content">
          <Outlet />
        </main>
      </div>
    </div>
  )
}

