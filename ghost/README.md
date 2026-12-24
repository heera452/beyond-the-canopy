# EcoSage AI — Mission 02: The Ghost Population

**Sampling-Bias Correction, Hierarchical Occupancy Modeling & Field-Verification Optimization**

Integrated directly inside the existing `ps2new` EcoSage AI platform (`backend/`, `frontend/`, `ai/`, and `ghost/`).

---

## 1. Mission Overview

Ecological monitoring campaigns across **CENTRAL**, **NORTH**, and **SOUTH** forest regions (120 sites × 10 species × 4 survey waves `W0–W3`) report contradictory biodiversity trends:

- **NORTH** appears to collapse catastrophically (`-44.2%` naive detections).
- **CENTRAL** shows a steep apparent decline (`-30.4%` naive detections).
- **SOUTH** appears to experience a biodiversity boom (`+13.3%` naive detections).

However, **survey effort, environmental interference, and detector firmware changed over time**:
- Active monitoring minutes dropped ~45–55% in `CENTRAL` and `NORTH` during `W2–W3` (while remaining stable in `SOUTH`).
- Acoustic `noise_index` jumped in `NORTH`; camera `obstruction_index` rose in `CENTRAL`; `rain_index` peaked in `W1` and `W3`.
- **Firmware `F2`** rolled out across `SOUTH` (100% in `W2–W3`) and partially in `CENTRAL`/`NORTH` (33% in `W2–W3`). On labelled CAL sites, `F2` more than doubled the **false-positive rate** (`p10 ≈ 0.088` vs `F1 ≈ 0.039`) while moderately increasing sensitivity (`p11`).

Mission 02 corrects these sampling and detector biases to reveal **genuine ecological trends**, quantify **posterior uncertainty**, identify **likely undetected ("ghost") presences** and **likely false positives**, and select the **optimal field-verification sites** under strict resource constraints (`budget = 30`, `≥ 2 sites per region`).

---

## 2. Six Raw Datasets (`ghost/data/` — Immutable)

| File | Raw Rows | Cols | Clean Rows | Role | Key Data-Quality Findings |
|---|---:|---:|---:|---|---|
| `sites.csv` | 120 | 6 | 120 | Site metadata & `audit_cost` (1–5) | Balanced: 40 sites/region (`CENTRAL`, `NORTH`, `SOUTH`) |
| `species.csv` | 10 | 5 | 10 | Guild, suitability & conservation weight | 5 guilds, `audio_suitability`, `camera_suitability`, weights 1–4 |
| `habitat_by_wave.csv` | 492 | 6 | 480 | Dynamic habitat covariates by wave | 12 exact dupes, whitespace/case, nulls, out-of-range sentinels (`-0.25`, `1.27`) |
| `surveys.csv` | 5,864 | 12 | 5,760 | Replicate effort, firmware & weather | 104 exact dupes, whitespace/case, 451 zero-effort surveys, `active_minutes=-5` (19), over-scheduled (16), OOR indices |
| `detector_outputs.csv` | 58,637 | 5 | 57,600 | Replicate detections, scores & event counts | 1,037 exact dupes, mixed text booleans (`true`/`false`), 260 `%`-string scores, negative `event_count=-1` (138), OOR scores (`-0.12`, `1.14`) |
| `reference_occupancy.csv` | 2,400 | 4 | 2,400 | **CAL-only** ground-truth occupancy (`0/1`) | Exactly 60 CAL sites (20/region); **60 BLIND sites withheld** |

Raw files in `ghost/data/` are **never modified**. Clean processed copies and audit logs are written to `ghost/processed/`.

---

## 3. Data Preprocessing & Reproducibility (`ghost/services/preprocessing.py`)

Every transformation is deterministic and recorded in `ghost/processed/cleaning_log.json`:
1. Trims whitespace and normalizes casing (`site_id`, `survey_id`, `species_id`, `wave`, `firmware` uppercase; `modality`, `time_of_day`, `guild` lowercase).
2. Removes exact duplicate keys across `habitat_by_wave` (12), `surveys` (104), and `detector_outputs` (1,037) after verifying zero conflicting duplicates.
3. Normalizes `reported_detection` (`'true'`/`'false'` → `1`/`0`).
4. Parses percentage-string `model_score` values (e.g., `'7.16%'` → `0.0716`) and clips `[0, 1]`.
5. Replaces negative `event_count` (`-1`) with `NaN`; replaces negative `active_minutes` (`-5`, which still have valid detector outputs) with CAL-only wave×modality median; caps `active_minutes ≤ scheduled_minutes`.
6. Clips habitat/environmental indices to `[0, 1]` and imputes missing values using **CAL-only** medians to prevent any BLIND data leakage.
7. Joins `reference_occupancy.csv` **exclusively onto the 60 CAL sites**. BLIND tables contain zero ground-truth columns.

---

## 4. Mathematical & Statistical Framework (`ghost/models/occupancy.py`)

### Hierarchical False-Positive Occupancy-Detection Model (Royle-Link Extension)

For site $i$, species $s$, survey wave $t \in \{W0, W1, W2, W3\}$, and replicate survey $v \in \{1, \dots, V_{i,t}\}$:

1. **Ecological State Process (Prior Occupancy $\psi$)** — fit **strictly on ecological covariates** (no firmware, effort, noise, rain, or obstruction):
   $$Z_{i,s,t} \sim \text{Bernoulli}(\psi_{i,s,t}), \qquad \text{logit}(\psi_{i,s,t}) = f_\psi(X^{\text{eco}}_{i,s,t})$$
   using `canopy_fraction`, `fragmentation`, `disturbance_index`, `water_availability`, `elevation_m`, `initial_canopy`, `initial_isolation`, `canopy_delta`, `species_id`, `guild`, `region`, `wave`, and regularized L2 interactions.

2. **Observation Process** — generalizes $Y \sim \text{Bernoulli}(Z \cdot p)$ to explicitly model **firmware-driven false positives**:
   $$Y_{i,s,t,v} \mid Z_{i,s,t}=1 \sim \text{Bernoulli}(p_{11}(i,s,t,v))$$
   $$Y_{i,s,t,v} \mid Z_{i,s,t}=0 \sim \text{Bernoulli}(p_{10}(i,s,t,v))$$
   using `species_id`, `modality`, `firmware`, `time_of_day`, `wave`, `log_active_minutes`, `effort_fraction`, `noise_index`, `obstruction_index`, `rain_index`, `modality_suitability`, and modality/firmware interactions.

3. **Exact Bayesian Posterior Update** (with CV-calibrated correlation dampening $\lambda$):
   $$\text{logit}\, P(Z_{i,s,t}=1 \mid \mathbf{Y}_{i,s,t}, \mathbf{X}_{i,s,t}) = \text{logit}(\hat{\psi}_{i,s,t}) + \lambda \sum_{v=1}^{V_{i,t}} \left[ Y_v \log\frac{\hat{p}_{11,v}}{\hat{p}_{10,v}} + (1 - Y_v) \log\frac{1 - \hat{p}_{11,v}}{1 - \hat{p}_{10,v}} \right]$$

### Strict CAL / BLIND Separation
- All scalers, encoders, occupancy weights, detection weights (`p11`, `p10`), and correlation-damping $\lambda$ are fit **exclusively on the 60 CAL sites**.
- Evaluation uses **5-fold `GroupKFold` grouped by `site_id`** (12 held-out sites per fold; zero site overlap).
- **BLIND** sites (60 sites) are transformed and predicted strictly out-of-sample with zero label access.

### 5-Fold Site-Grouped Cross-Validation Benchmark (CAL Only)

| Model | ROC-AUC | Brier ↓ | Log-Loss ↓ | ECE ↓ | F1 | Sp. Trend MAE ↓ | Reg. Trend MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive Any Detection | 0.7440 | 0.2571 | 3.5517 | 0.2571 | 0.7819 | 0.1183 | 0.0650 |
| Naive Detection Rate | 0.8903 | 0.2915 | 1.1900 | 0.3443 | 0.1561 | 0.0930 | 0.0351 |
| MacKenzie (No FP, `p10≈0`) | 0.9311 | 0.1412 | 0.5443 | 0.1285 | 0.8322 | 0.0962 | 0.0754 |
| Ecological Prior Only ($\psi$) | 0.7335 | 0.2108 | 0.6178 | 0.0410 | 0.6745 | 0.0191 | 0.0104 |
| False-Positive Bayes ($\lambda=1.0$) | 0.9461 | 0.0903 | 0.2930 | 0.0213 | 0.8728 | 0.0377 | 0.0051 |
| **False-Positive Bayes (Calibrated, $\lambda=0.975$)** | **0.9460** | **0.0905** | **0.2930** | **0.0200** | **0.8733** | **0.0374** | **0.0053** |

---

## 5. Key Ecological Findings

- **CENTRAL (Risk 76.4 — Rank #1)**: **Genuine Ecological Decline** (`-10.9 pp`, 95% CI `[-14.8, -8.9]`; CAL true `-9.5 pp`, BLIND `-11.6 pp`), driven by canopy loss, fragmentation, and disturbance — not just effort drops.
- **NORTH (Risk 43.0 — Rank #2)**: **Exaggerated Decline (Effort & Noise Bias)** (naive `-44.2%`, corrected `-6.0 pp`, 95% CI `[-9.5, -2.4]`; CAL true `-4.5 pp`, BLIND `-7.4 pp`).
- **SOUTH (Risk 28.8 — Rank #3)**: **Misleading Apparent Increase (Firmware Bias)** (naive **`+13.3%`**, corrected **`-3.1 pp`**, 95% CI `[-5.4, -0.3]`; CAL true `-1.5 pp`, BLIND `-4.0 pp`).
- **Non-detection never implies extinction**: `extinct_flag` is `false` for all species; likely undetected presences are flagged explicitly for field audit.

---

## 6. Uncertainty Estimation

- **Site-cluster bootstrap** ($B = 60$ resamples of the 60 CAL sites) quantifies posterior parameter uncertainty for every `(site, species, wave)` estimate, `(species, wave)` curve, `(region, wave)` curve, and `W0 → W3` trend delta.
- Reports `95% CI [ci_low, ci_high]`, `ci_width`, `param_std`, `bernoulli_std`, and binary Shannon entropy `entropy_bits` $\in [0, 1]$.

---

## 7. Field-Verification Site Optimization (`ghost/optimization/site_selector.py`)

Solved exactly using **Mixed-Integer Linear Programming (`scipy.optimize.milp` / HiGHS)**:

$$\max_{x \in \{0,1\}^N} \sum_{i=1}^N \text{score}_i \cdot x_i \quad \text{s.t.} \quad \sum_{i=1}^N \text{audit\_cost}_i \cdot x_i \le 30, \qquad \sum_{i \in r} x_i \ge 2 \;\;\forall r \in \{\text{CENTRAL}, \text{NORTH}, \text{SOUTH}\}$$

- Uses actual `audit_cost` values from `sites.csv`.
- Default solution selects **25 optimal sites** using **30 / 30 units** (0 remaining): `CENTRAL`: 7 sites (cost 7), `NORTH`: 12 sites (cost 16), `SOUTH`: 6 sites (cost 7).
- Explicitly reports infeasibility (and minimum required budget) if constraints cannot be satisfied.

---

## 8. Assumptions & Limitations

1. Conditional independence of replicate visits within a site-wave given $Z_{i,s,t}$ is approximated via the CV-calibrated dampening factor $\lambda$.
2. The ecological prior assumes stationarity across CAL and BLIND site covariate distributions; domain shift between splits is reflected in BLIND uncertainty.
3. Non-detections never prove local or global extinction (`extinct_flag = false`).
4. Firmware `F2` is completely confounded with wave (`W2–W3`) in `SOUTH`, so `p10` identification relies on `F1`/`F2` overlap across `CENTRAL` and `NORTH` CAL sites.

---

## 9. API Endpoints (`/api/ghost/*`)

- `GET /api/ghost/overview` — Headline metrics, model summary, regional paradox, optimization summary
- `GET /api/ghost/inventory` — Six-dataset inventory, schemas, SHA-256 hashes, cross-table joins
- `GET /api/ghost/data-quality` — Quality issues, cleaning log, inconsistency counts
- `GET /api/ghost/occupancy` — Species/region wave probabilities, CV metrics, detection diagnostics
- `GET /api/ghost/changes` — Species trends, ghost presences, false-positive alerts
- `GET /api/ghost/uncertainty` — Bootstrap uncertainty stats & entropy histogram
- `GET /api/ghost/regions` — Regional ecological risk rankings & trajectories
- `GET /api/ghost/sites` — All 120 sites with priority scores, risk components & costs
- `GET /api/ghost/optimize` / `POST /api/ghost/optimize` — Exact MILP solver (supports custom budget, `min_per_region`, `split_filter`, weights, exclusions)
- `POST /api/ghost/recompute` — Re-run full offline pipeline from immutable raw CSVs
- `GET /api/ghost/export?format=json|selected_csv|species_csv|sites_csv` — Downloadable exports

---

## 10. Frontend Integration

- Added `/ghost` route in `frontend/src/App.jsx` and sidebar link in `frontend/src/components/layout/AppLayout.jsx`.
- Implemented `frontend/src/pages/GhostPopulation.jsx` using the existing EcoSage AI design system (Recharts, Lucide icons, `StatCard`, `ChartCard`).
- Five interactive tabs: **Overview & Paradox**, **Occupancy & Bias**, **Uncertainty & Ghosts**, **Field Optimization**, and **Datasets & Quality**.

---

## 11. Offline Execution & Dependencies

No internet access or external API keys are required for Mission 02. All core libraries (`numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`, `fastapi`, `pydantic`, `pytest`) are already listed in `backend/requirements.txt`.

### Run the Offline Pipeline
```powershell
python -c "from ghost.services.pipeline import run_full_pipeline; run_full_pipeline()"
```

### Run Backend & Frontend
```powershell
uvicorn backend.app.main:app --reload --port 8000
cd frontend; npm run dev
```
Open `http://localhost:5173/ghost`.

### Run Tests
```powershell
pytest ghost/tests/test_ghost_pipeline.py -v
```
