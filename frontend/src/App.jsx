import React from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import AppLayout from './components/layout/AppLayout'
import Landing from './pages/Landing'
import Dashboard from './pages/Dashboard'
import AudioAnalysis from './pages/AudioAnalysis'
import ImageAnalysis from './pages/ImageAnalysis'
import UnknownDiscoveries from './pages/UnknownDiscoveries'
import Biodiversity from './pages/Biodiversity'
import Investigation from './pages/Investigation'
import History from './pages/History'
import GhostPopulation from './pages/GhostPopulation'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route element={<AppLayout />}>
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/audio" element={<AudioAnalysis />} />
          <Route path="/image" element={<ImageAnalysis />} />
          <Route path="/ghost" element={<GhostPopulation />} />
          <Route path="/discoveries" element={<UnknownDiscoveries />} />
          <Route path="/biodiversity" element={<Biodiversity />} />
          <Route path="/investigations" element={<Investigation />} />
          <Route path="/history" element={<History />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  )
}

