"""Pure relativistic kinematics and 4-lepton resonance classification functions.

All energy, momentum, and invariant mass values use GeV (natural units, c = 1).
Beam axis lies along +Z.
"""

import math
import statistics
from collections.abc import Sequence
from typing import Literal

from app.schemas import TrackV1

Z_BOSON_MASS_GEV = 91.1876
Z_WINDOW_MIN_GEV = 81.0
Z_WINDOW_MAX_GEV = 101.0
HIGGS_WINDOW_MIN_GEV = 120.0
HIGGS_WINDOW_MAX_GEV = 130.0

MEV_DETECTION_MEDIAN_PT = 1000.0
MEV_TO_GEV_SCALE = 1000.0

Z_BOSON_LABEL = "Z Boson Candidate (~91.2 GeV)"
HIGGS_BOSON_LABEL = "Higgs Boson Candidate (~125.1 GeV)"
BACKGROUND_LABEL = "Standard Model Continuum / Background"

_FOUR_LEP_PAIRINGS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((0, 1), (2, 3)),
    ((0, 2), (1, 3)),
    ((0, 3), (1, 2)),
)


def normalize_energy_units(
    pt: Sequence[float],
    energy: Sequence[float],
) -> tuple[list[float], list[float], Literal["GeV", "MeV"]]:
    """Normalize lepton pT and energy sequences to GeV.

    Detects MeV when the median pT exceeds 1000.0, dividing both arrays by 1000.0.
    Returns (pt_gev, energy_gev, detected_original_unit).
    """
    if len(pt) != len(energy):
        raise ValueError("pt and energy sequences must have the same length")
    if not pt:
        return ([], [], "GeV")

    median_pt = statistics.median(pt)
    if median_pt > MEV_DETECTION_MEDIAN_PT:
        return (
            [float(val) / MEV_TO_GEV_SCALE for val in pt],
            [float(val) / MEV_TO_GEV_SCALE for val in energy],
            "MeV",
        )
    return ([float(val) for val in pt], [float(val) for val in energy], "GeV")


def cylindrical_to_cartesian(
    pt_gev: float,
    eta: float,
    phi: float,
) -> tuple[float, float, float]:
    """Convert cylindrical collider coordinates (pT, eta, phi) to Cartesian (px, py, pz)."""
    px = pt_gev * math.cos(phi)
    py = pt_gev * math.sin(phi)
    pz = pt_gev * math.sinh(eta)
    return (px, py, pz)


def invariant_mass_gev(
    energies: Sequence[float],
    px: Sequence[float],
    py: Sequence[float],
    pz: Sequence[float],
) -> float:
    """Compute invariant mass M = sqrt(max(0, (sum E)^2 - |sum p|^2)) in GeV."""
    n = len(energies)
    if not (len(px) == n and len(py) == n and len(pz) == n):
        raise ValueError("energies, px, py, and pz sequences must have the same length")

    total_e = sum(energies)
    total_px = sum(px)
    total_py = sum(py)
    total_pz = sum(pz)
    mass_sq = total_e**2 - total_px**2 - total_py**2 - total_pz**2
    return math.sqrt(max(0.0, mass_sq))


def delta_r(eta1: float, phi1: float, eta2: float, phi2: float) -> float:
    """Compute angular separation Delta R with Delta phi wrapped strictly into [-pi, pi]."""
    deta = eta1 - eta2
    raw_dphi = phi1 - phi2
    dphi = math.atan2(math.sin(raw_dphi), math.cos(raw_dphi))
    return math.hypot(deta, dphi)


def min_lepton_delta_r(etas: Sequence[float], phis: Sequence[float]) -> float:
    """Return the minimum pairwise Delta R across all distinct lepton pairs."""
    if len(etas) != len(phis):
        raise ValueError("etas and phis sequences must have the same length")
    if len(etas) < 2:
        raise ValueError("At least two leptons are required to compute min_lepton_delta_r")

    return min(
        delta_r(etas[i], phis[i], etas[j], phis[j])
        for i in range(len(etas))
        for j in range(i + 1, len(etas))
    )


def _is_ossf(track_a: TrackV1, track_b: TrackV1) -> bool:
    return track_a.pdg_id == track_b.pdg_id and (track_a.charge + track_b.charge == 0)


def _pair_mass_gev(track_a: TrackV1, track_b: TrackV1) -> float:
    return invariant_mass_gev(
        (track_a.energy_gev, track_b.energy_gev),
        (track_a.px, track_b.px),
        (track_a.py, track_b.py),
        (track_a.pz, track_b.pz),
    )


def select_and_pair_4lep(
    tracks: Sequence[TrackV1],
) -> tuple[Literal["4e", "4mu", "2e2mu"], tuple[float, float]] | None:
    """Validate 4-lepton OSSF selection cuts and return (channel, (m12, m34)).

    For 4e and 4mu events (two valid OSSF pairings), selects the pairing whose leading
    pair mass m12 is closest to the nominal Z boson mass (91.1876 GeV).
    Returns None if any selection cut fails.
    """
    if len(tracks) != 4:
        return None
    if sum(track.charge for track in tracks) != 0:
        return None

    n_electrons = sum(1 for track in tracks if track.pdg_id == 11)
    n_muons = sum(1 for track in tracks if track.pdg_id == 13)

    channel: Literal["4e", "4mu", "2e2mu"]
    if n_electrons == 4:
        channel = "4e"
    elif n_muons == 4:
        channel = "4mu"
    elif n_electrons == 2 and n_muons == 2:
        channel = "2e2mu"
    else:
        return None

    candidates: list[tuple[float, float]] = []
    for (i1, i2), (i3, i4) in _FOUR_LEP_PAIRINGS:
        if _is_ossf(tracks[i1], tracks[i2]) and _is_ossf(tracks[i3], tracks[i4]):
            m_first = _pair_mass_gev(tracks[i1], tracks[i2])
            m_second = _pair_mass_gev(tracks[i3], tracks[i4])
            if abs(m_first - Z_BOSON_MASS_GEV) <= abs(m_second - Z_BOSON_MASS_GEV):
                candidates.append((m_first, m_second))
            else:
                candidates.append((m_second, m_first))

    if not candidates:
        return None

    best_pair = min(
        candidates,
        key=lambda masses: (
            abs(masses[0] - Z_BOSON_MASS_GEV),
            abs(masses[1] - Z_BOSON_MASS_GEV),
        ),
    )
    return (channel, best_pair)


def classify_resonance(tracks: Sequence[TrackV1]) -> tuple[float, str, bool]:
    """Compute invariant mass and classify resonance candidate for selected tracks.

    Returns (invariant_mass_gev, resonance_label, is_valid_neutral_pair).
    """
    mass = invariant_mass_gev(
        [track.energy_gev for track in tracks],
        [track.px for track in tracks],
        [track.py for track in tracks],
        [track.pz for track in tracks],
    )

    if len(tracks) == 2:
        is_valid = _is_ossf(tracks[0], tracks[1])
        if is_valid and Z_WINDOW_MIN_GEV <= mass <= Z_WINDOW_MAX_GEV:
            return (mass, Z_BOSON_LABEL, True)
        return (mass, BACKGROUND_LABEL, is_valid)

    if len(tracks) == 4:
        is_valid = select_and_pair_4lep(tracks) is not None
        if is_valid and HIGGS_WINDOW_MIN_GEV <= mass <= HIGGS_WINDOW_MAX_GEV:
            return (mass, HIGGS_BOSON_LABEL, True)
        return (mass, BACKGROUND_LABEL, is_valid)

    return (mass, BACKGROUND_LABEL, False)
