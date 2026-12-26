# LHC 3D Collision Replay & Higgs-Hunt Sandbox

Interactive WebGL2 3D replay and relativistic invariant-mass sandbox built on real ATLAS 13 TeV Open Data four-lepton collisions ($H \to ZZ^* \to 4\ell$).

<!-- Replace OWNER/lhc-higgs-sandbox with your GitHub repository slug after pushing -->
![CI](https://img.shields.io/github/actions/workflow/status/sayedjawaad786/lhc-higgs-sandbox/ci.yml?branch=main&label=CI)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)
![Three.js WebGL2](https://img.shields.io/badge/Three.js-WebGL2-000000?logo=threedotjs&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-22C55E)
[![Render Blueprint](https://img.shields.io/badge/Render-Blueprint-46E3B7?logo=render&logoColor=black)](render.yaml)

**Live Demo:** https://lhc-higgs-sandbox.onrender.com *(placeholder — deploy via `render.yaml`)*

<!-- Drop a 16:9 viewport capture of the 3D collision console at docs/preview.png to enable this embed -->
![LHC Higgs-Hunt Sandbox 3D collision viewport](docs/preview.png)

## Physics & ML Highlights

- **Real ATLAS 13 TeV Collisions:** Ingests the CERN ATLAS Open Data `2025e-13tev-beta` `exactly4lep` skim (400 curated $H \to ZZ^* \to 4\ell$ candidate events across `4e`, `4mu`, and `2e2mu` channels).
- **Exact Relativistic Kinematics:** Reconstructs 4-vector invariant mass $m_{4\ell} = \sqrt{(\sum E)^2 - |\sum \vec{p}|^2}$ directly from lepton energy-momentum components in natural units (GeV, $c = 1$), using pure, unit-tested functions isolated from HTTP and rendering layers.
- **ATLAS $Z$-Closest OSSF Pairing:** Disambiguates opposite-sign, same-flavor lepton pairs by selecting the pair closest to the nominal $Z$-boson pole mass ($m_Z \approx 91.1876\text{ GeV}$) to label $Z_1$ and $Z_2^*$.
- **Unsupervised Anomaly Detection:** Scores event-level kinematic feature vectors offline with `StandardScaler` + `IsolationForest` to surface unusual high-mass or asymmetric topologies alongside the Higgs window.
- **60 FPS WebGL2 Helix Replay:** Renders charged-lepton tracks as helical trajectories inside a cylindrical detector cutaway in Three.js with explicit GPU geometry/material disposal on event transitions.

## System Architecture

```mermaid
flowchart LR
    CERN["CERN ATLAS Open Data\n(2025e-13tev-beta .root)"] --> Pipeline["Offline Ingestion Pipeline\n(uproot, awkward, scikit-learn)"]
    Pipeline --> Cache["Normalized Event Cache\n(data/processed/events_cache.json)"]
    Schema["Frozen Contract\n(contracts/event_schema.v1.json)"] -.->|validates| Pipeline
    Schema -.->|validates| API["Stateless FastAPI Engine\n(backend/app/)"]
    Cache --> API
    API -->|"/api/* JSON + static SPA"| UI["Three.js WebGL2 Console\n(frontend/dist)"]
```

- **Strict runtime isolation:** `backend/app/` never imports `uproot`, `awkward`, `atlasopenmagic`, or `scikit-learn`; the production Docker image ships only `fastapi`, `uvicorn`, and `pydantic`.
- **Single-service deployment:** FastAPI registers all `/api/*` routes before mounting `/assets` and serving `frontend/dist/index.html`, ensuring unknown `/api/*` paths always return JSON `404`.
- **Schema-first contract:** [`contracts/event_schema.v1.json`](contracts/event_schema.v1.json) is the single source of truth for event payloads across the pipeline, API, and TypeScript client.

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, dataset release identifier, and loaded event counts (`event_count`, `higgs_window_count`, `anomaly_count`). |
| `GET` | `/api/events` | Paginated event catalog supporting `channel`, `higgs_only`, `anomalies_only`, `sort_by`, `order`, `limit`, and `offset`. |
| `GET` | `/api/events/histogram` | Binned $m_{4\ell}$ invariant-mass spectrum with `bin_width_gev`, `min_gev`, `max_gev`, and `anomalies_only` filters. |
| `GET` | `/api/events/{event_id}` | Full `CollisionEventV1` payload including all four lepton tracks and kinematic metadata. |
| `POST` | `/api/reconstruct` | Computes exact invariant mass, net charge, and resonance classification (`H`, `Z`, etc.) for any selected subset of `track_ids` in an event. |

## Quick Start

### Local Development

Start the FastAPI backend and Vite dev server in two terminals:

```bash
# Terminal 1 — Backend API (http://localhost:8000)
cd backend && uvicorn app.main:app --reload --port 8000

# Terminal 2 — Frontend Dev Server (http://localhost:5173)
cd frontend && npm run dev
```

### Single-Command Docker Run

Builds the TypeScript/Three.js bundle in Stage 1 and serves both the API and SPA from a lean non-root Python 3.12 container on port `10000`:

```bash
docker build -t lhc-higgs-sandbox . && docker run --rm -p 10000:10000 lhc-higgs-sandbox
```

Open http://localhost:10000 in your browser (health check: http://localhost:10000/api/health).

### Render Blueprint Deployment

The repository includes a [`render.yaml`](render.yaml) Blueprint targeting Render's free-tier Docker web service with `/api/health` readiness checks, `EVENTS_CACHE_PATH=/app/data/processed/events_cache.json`, and `FRONTEND_DIST_DIR=/app/frontend/dist`.

## Repository Layout

```text
contracts/event_schema.v1.json   # Single source of truth for event JSON schema
backend/pipeline/                # Offline CERN .root ingestion & IsolationForest scoring
backend/app/                     # Stateless FastAPI server & static SPA serving
backend/requirements-prod.txt    # Lean runtime-only dependencies for Docker
data/processed/                  # Pre-processed 400-event cache & single-event sample
frontend/                        # Vite + strict TypeScript + Three.js WebGL2 app
Dockerfile                       # Multi-stage production build (Node 22 -> Python 3.12)
render.yaml                      # Single-service Render Blueprint
.github/workflows/ci.yml         # Parallel backend (ruff/mypy/pytest) & frontend CI
```

## Data Attribution

Collision data is sourced from the **ATLAS Collaboration at CERN** — specifically the **2025 beta 13 TeV Open Data for Education & Outreach** release (`2025e-13tev-beta`, `exactly4lep` skim), published under the **CC0 1.0 Public Domain** dedication.

This project is an independent educational visualization and is not officially endorsed by CERN or the ATLAS Collaboration.

## License

Released under the [MIT License](LICENSE).
