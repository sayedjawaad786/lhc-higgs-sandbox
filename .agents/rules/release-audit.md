---
trigger: manual
description: "Enterprise readiness & security audit rubric invoked explicitly via @release-audit.md."
---

# Pre-Release Audit Checklist
1. Verify zero WebGL console errors and zero leaked geometries after switching 10 consecutive events.
2. Confirm `pytest` passes 100%, including exact invariant-mass test cases for Z (91.19 GeV) and Higgs (125.1 GeV).
3. Confirm `ruff check` and `npm run typecheck && npm run build` pass with zero warnings.
4. Verify no raw `.root` files, `.env` secrets, or absolute local Windows paths are committed.