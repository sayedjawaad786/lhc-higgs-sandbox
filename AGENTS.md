# LHC 3D Collision Replay & Higgs-Hunt Sandbox

## Architecture & Boundaries
- Monorepo with strict separation:
  - `contracts/event_schema.v1.json`: Single source of truth for all event payloads. Never change payload keys without updating this file first.
  - `backend/pipeline/`: Offline CERN `.root` ingestion, kinematic math, and IsolationForest scoring. Writes `data/processed/events_cache.json` and `data/processed/sample_1_event.json`.
  - `backend/app/`: Stateless FastAPI server. Never imports `uproot` or `atlasopenmagic` at runtime; reads cached JSON only.
  - `frontend/`: Vite + strict TypeScript + Three.js WebGL visualizer.
- Reference `data/processed/sample_1_event.json` when inspecting data shapes. Never read full cache or raw `.root` files.

## Engineering Standards
- Every physics formula must live in pure, unit-tested functions (never inline in route handlers or Three.js render loops).
- All energy, momentum, and invariant mass values across API and UI MUST be normalized to **GeV** (natural units, $c = 1$).
- Run tests (`pytest` / `npm run typecheck`) after every milestone before reporting completion.
- Keep edits minimal and scoped to the current phase. Do not refactor unrelated files.