---
name: build-check
description: Runs backend linting (ruff), static type checks (mypy), and frontend TypeScript compilation plus Vite production build. Don't use for physics math validation (use verify-physics instead).
---

# Full-Stack Build & Type Gate

1. Run `ruff check backend/` and `mypy --config-file backend/pyproject.toml backend/app backend/pipeline`.
2. Run `npm run typecheck` and `npm run build` inside `frontend/`.
3. Fix only reported lint or type errors without altering unrelated logic.