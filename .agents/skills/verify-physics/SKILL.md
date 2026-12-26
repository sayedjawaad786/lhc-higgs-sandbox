---
name: verify-physics
description: Runs backend physics unit tests and validates the CERN event cache against the v1 schema. Don't use for frontend TypeScript or Three.js build checks (use build-check instead).
---

# Physics Verification Protocol

1. Run `pytest backend/tests -v` from the repo root.
2. Verify `data/processed/sample_1_event.json` exists and passes Pydantic validation against `backend/app/schemas.py`.
3. Confirm at least one cached event falls within the 120–130 GeV Higgs mass window and at least one pair falls near 91.2 GeV.
4. Report pass/fail concisely. If any test fails, pinpoint the exact formula or branch mismatch before proposing a fix.