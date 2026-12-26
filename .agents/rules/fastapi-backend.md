---
trigger: glob
globs: "backend/app/**/*.py, backend/tests/test_api*.py"
description: "FastAPI architecture, Pydantic v2 validation, and error-handling conventions."
---

# FastAPI Backend Rules

1. **Startup Lifespan:** Load `data/processed/events_cache.json` once inside FastAPI's `lifespan` context manager into an immutable in-memory index keyed by `event_id`.
2. **Thin Routers:** Routers handle HTTP parsing and status codes only. Place invariant-mass reconstruction and resonance classification in `backend/app/services/kinematics.py`.
3. **Strict Contracts:** All request/response models must inherit from Pydantic v2 `BaseModel` with `ConfigDict(extra="forbid")` matching `contracts/event_schema.v1.json`.
4. **Resonance Labeling:**
   - 2 opposite-charge same-flavor leptons in `[81.0, 101.0]` GeV -> `"Z Boson Candidate (~91.2 GeV)"`
   - 4 net-neutral paired leptons in `[120.0, 130.0]` GeV -> `"Higgs Boson Candidate (~125.1 GeV)"`
   - Otherwise -> `"Standard Model Continuum / Background"`
5. **CORS & Health:** Expose `GET /api/health` returning loaded event count and dataset release tag. Restrict CORS to `http://localhost:5173` via env var with safe dev default.