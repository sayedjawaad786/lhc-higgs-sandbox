---
trigger: glob
globs: "backend/pipeline/**/*.py, backend/tests/test_physics*.py"
description: "CERN ATLAS 13 TeV data ingestion, relativistic kinematics, and ML anomaly rules."
---

# Physics Pipeline Rules

1. **Data Source:** Use `atlasopenmagic` with release `2025e-13tev-beta` and skim `exactly4lep` (fallback: local CERN 13 TeV 4-lepton `.root` file). Set `ATLASOPENMAGIC_NO_UPDATE_CHECK=1` in scripts.
2. **Unit Normalization Guard:** Automatically detect MeV vs GeV by checking median `lep_pt`. If median > 1000, divide `lep_pt` and `lep_e` by `1000.0`. Log the unit decision explicitly.
3. **4-Lepton Selection Cuts:**
   - Exactly 4 leptons per event (`len(lep_pt) == 4`).
   - Net electric charge equals zero (`sum(lep_charge) == 0`).
   - Two opposite-charge, same-flavor pairs (`4e`, `4mu`, or `2e2mu` using PDG IDs `11` and `13`).
4. **Kinematics (Beam along +Z):**
   - `px = pt * cos(phi)`, `py = pt * sin(phi)`, `pz = pt * sinh(eta)`
   - Invariant mass: `M = sqrt(max(0.0, (sum E)^2 - (sum px)^2 - (sum py)^2 - (sum pz)^2))`
   - Never allow negative floating-point rounding inside `sqrt`.
5. **Deterministic ML Scoring:** Fit `IsolationForest(random_state=42, contamination=0.05)` on standardized features `[pt_1..pt_4, m4l, m12, m34, min_delta_r]`.
6. **Output Artifacts:** Write full processed dataset to `data/processed/events_cache.json` and write the first Higgs-window event (120–130 GeV) to `data/processed/sample_1_event.json`.