---
trigger: glob
globs: "frontend/src/**/*.ts, frontend/src/**/*.css, frontend/index.html"
description: "Three.js WebGL architecture, helix geometry, memory disposal, and TypeScript conventions."
---

# Three.js Frontend Rules

1. **Strict TypeScript:** Zero `any` types. Mirror `contracts/event_schema.v1.json` in `frontend/src/types/event.ts`.
2. **Memory Safety (Critical):** Whenever switching collision events, explicitly call `.dispose()` on previous track `BufferGeometry` and `Material` instances and remove them from the event `THREE.Group` to prevent WebGL memory leaks.
3. **Detector Coordinate Mapping:**
   - Proton beam axis = Three.js `Z` axis.
   - Coaxial wireframe layers: Beam Pipe (r=0.2), Inner Silicon Tracker (r=2.5, translucent cyan), Calorimeter Cylinder (r=5.0, subtle green), Outer Muon Chambers (r=8.5, red wireframe segments).
4. **Magnetic Helix Math:**
   - Pure function in `frontend/src/physics/helix.ts`.
   - Curvature proportional to `charge / max(pt, 2.0)` with B-field = 2.0 T along +Z.
   - Electrons (`pdg_id === 11`, neon green) terminate at Calorimeter radius (r=5.0) with an energy-scaled deposit bar; Muons (`pdg_id === 13`, bright crimson) pierce to Outer Muon Chambers (r=8.5).
5. **60 FPS Scrubber:** Precompute track `TubeGeometry` once per event load; scrub time `t in [0, 1]` using `geometry.setDrawRange(0, count)`—never rebuild geometry per animation frame.