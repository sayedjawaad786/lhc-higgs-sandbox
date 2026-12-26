import { Vector3 } from 'three';

import type { TrackV1 } from '../types/event.ts';

export const MAGNETIC_FIELD_TESLA = 2.0;
export const BEAM_PIPE_RADIUS = 0.2;
export const INNER_TRACKER_RADIUS = 2.5;
export const CALORIMETER_RADIUS = 5.0;
export const MUON_CHAMBER_RADIUS = 8.5;
export const DETECTOR_HALF_LENGTH = 11.0;

export interface HelixResult {
  points: Vector3[];
  endPoint: Vector3;
  impactRadius: number;
}

/**
 * Pure analytical helix generator for a charged lepton in a uniform
 * 2.0 T axial magnetic field along +Z starting at the interaction point (0, 0, 0).
 */
export function generateHelixPoints(track: TrackV1, steps = 96): HelixResult {
  const safeSteps = Math.max(2, Math.floor(steps));
  const targetRadius = track.pdg_id === 11 ? CALORIMETER_RADIUS : MUON_CHAMBER_RADIUS;

  // Higher pT gives a stiffer, straighter track; lower pT curves visibly.
  const radius = Math.max(track.pt_gev, 2.0) / 1.2;

  const rawPt = Math.hypot(track.px, track.py);
  const pt = rawPt > 1e-6 ? rawPt : Math.max(track.pt_gev, 1e-6);
  const phi0 = rawPt > 1e-6 ? Math.atan2(track.py, track.px) : track.phi;
  const pzOverPt = track.pz / pt;

  // Lorentz force F = q (v x B) with B along +Z:
  // positive charge bends clockwise in the X-Y plane (turn = -1).
  const turn = track.charge >= 0 ? -1 : 1;
  const alpha0 = phi0 - turn * (Math.PI / 2);
  const centerX = -radius * Math.cos(alpha0);
  const centerY = -radius * Math.sin(alpha0);

  // Exact radial termination: r(theta) = 2 * R * |sin(theta / 2)|.
  const ratio = targetRadius / (2 * radius);
  const thetaMaxRadius = ratio < 1 ? 2 * Math.asin(ratio) : Math.PI * 1.5;

  // Longitudinal clamp so forward leptons stay inside |z| <= DETECTOR_HALF_LENGTH.
  const thetaMaxZ =
    Math.abs(pzOverPt) > 1e-6
      ? DETECTOR_HALF_LENGTH / (radius * Math.abs(pzOverPt))
      : Number.POSITIVE_INFINITY;

  const thetaMax = Math.min(thetaMaxRadius, thetaMaxZ);

  const points: Vector3[] = [];
  for (let i = 0; i <= safeSteps; i += 1) {
    const fraction = i / safeSteps;
    const theta = thetaMax * fraction;
    const alpha = alpha0 + turn * theta;
    const x = i === 0 ? 0 : centerX + radius * Math.cos(alpha);
    const y = i === 0 ? 0 : centerY + radius * Math.sin(alpha);
    const rawZ = i === 0 ? 0 : radius * theta * pzOverPt;
    const z = Math.max(-DETECTOR_HALF_LENGTH, Math.min(DETECTOR_HALF_LENGTH, rawZ));
    points.push(new Vector3(x, y, z));
  }

  const endPoint = points[points.length - 1].clone();
  const impactRadius = Math.hypot(endPoint.x, endPoint.y);

  return {
    points,
    endPoint,
    impactRadius,
  };
}
