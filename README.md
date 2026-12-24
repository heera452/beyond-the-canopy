# 🌿 EcoSage AI – Beyond the Canopy

### Multimodal AI for Biodiversity Discovery & Unknown Species Recognition

**OOTY HACKS 2026 | Team ID: OTY112**

EcoSage AI is an AI-powered biodiversity discovery platform that combines audio analysis, image recognition, multimodal evidence fusion, and ecological intelligence to support wildlife observation and biodiversity monitoring.

The platform also includes a Ghost Population module to investigate potential species under-detection, sampling bias, occupancy trends, and field-verification priorities.

## 🎯 Problem Statement

Traditional biodiversity monitoring can miss species because of:
- Environmental noise and poor-quality observations.
- Overlapping animal sounds.
- Limited camera-trap observations.
- Sampling bias and inconsistent survey methods.
- Difficulty identifying unfamiliar biological observations.

## 💡 Our Solution

EcoSage AI provides an integrated platform that analyzes wildlife audio and images, identifies known species candidates, highlights unusual observations, and supports ecological investigation.

## ✨ Key Features

### 1. Audio Intelligence
- Audio preprocessing using Librosa.
- Sound classification using pretrained AST where available.
- Spectrogram and waveform visualization.
- Audio observation history and explanations.

### 2. Image Intelligence
- Image classification using pretrained ResNet50.
- Image quality and visual analysis using OpenCV.
- Confidence and observation explanations.

### 3. Multimodal Evidence Fusion
- Combines audio and image evidence.
- Displays modality-specific evidence.
- Handles unverified observation pairings.
- Identifies agreement and partial agreement between modalities.

### 4. Unknown Discoveries
- DBSCAN and K-Means clustering.
- Discovery grouping and re-clustering.
- Supports investigation of unusual observations.

### 5. Ghost Population Intelligence
- Occupancy modelling.
- Sampling-bias analysis.
- Biodiversity trend analysis.
- Uncertainty and potential false-positive investigation.
- Field-verification site optimization.
- CAL and BLIND dataset workflows.

### 6. Interactive Dashboard
- Observation statistics.
- Biodiversity visualizations.
- Investigation management.
- Observation history.
- Ghost Population analytics.

## 🏗️ Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript |
| Backend | Python, FastAPI |
| AI / Deep Learning | AST, ResNet50 |
| Machine Learning | Scikit-learn, K-Means, DBSCAN |
| Audio Processing | Librosa |
| Computer Vision | OpenCV |
| Data Processing | Pandas, NumPy |
| Database | SQLite |
| Visualization | React-based charts |

## 📂 Project Structure

```text
beyond-the-canopy/
│
├── ai/
│   └── multimodal/
│
├── backend/
│   ├── app/
│   │   ├── database/
│   │   ├── models/
│   │   ├── routes/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── utils/
│   └── tests/
│
├── frontend/
│   └── src/
│       ├── components/
│       ├── pages/
│       └── services/
│
├── ghost/
│   ├── data/
│   ├── models/
│   ├── optimization/
│   ├── processed/
│   ├── results/
│   ├── services/
│   └── tests/
│
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites
- Python 3.10+
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/heera452/beyond-the-canopy.git
cd beyond-the-canopy
```

### 2. Set up the Python backend

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

Start the backend:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

Backend API documentation:

http://127.0.0.1:8000/docs

### 3. Set up the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open:

http://localhost:5173

## 🔌 API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/api/audio/analyze` | Audio analysis |
| POST | `/api/image/analyze` | Image analysis |
| GET | `/api/dashboard/stats` | Dashboard statistics |
| GET | `/api/observations` | List observations |
| GET | `/api/discoveries` | Discoveries and clustering |
| POST | `/api/discoveries/recompute` | Recompute and save clusters |
| POST | `/api/multimodal/fuse` | Multimodal evidence fusion |
| GET | `/api/biodiversity/analytics` | Biodiversity analytics |
| GET | `/api/investigations` | Investigation records |

## 🧪 Testing

Run backend bug-fix tests:

```bash
python -m pytest backend/tests/test_backend_bugfixes.py -v
```

Run Ghost Population tests:

```bash
python -m pytest ghost/tests/test_ghost_pipeline.py -v
```

Build the frontend:

```bash
npm --prefix frontend run build
```

## ⚠️ Model Limitations

- AST and ResNet50 use pretrained general-purpose models.
- Predictions are candidate classifications, not scientific confirmation of species identity.
- Novel observations require expert investigation and field verification.
- The platform is a biodiversity discovery and decision-support prototype, not a replacement for ecological field research.

## 🌍 Expected Impact

- Support biodiversity monitoring.
- Highlight potentially overlooked wildlife observations.
- Improve investigation prioritization.
- Help identify sampling bias.
- Support data-driven ecological decision-making.

## 👥 Team – OOTY HACKS 2026

| Team Member |
|---|
| HEERA J |
| AKSHAYA S |
| ARUNALEX B |
| DHARANI R |

**Team ID:** OTY112

---

### 🌱 Beyond the Canopy – Discover the Unknown. Protect the Unseen.
