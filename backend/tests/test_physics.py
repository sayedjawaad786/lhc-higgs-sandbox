"""Golden analytical physics tests and edge-case guards for kinematics and schemas."""

import math
from typing import Literal

import pytest
from pydantic import ValidationError

from app.schemas import CollisionEventV1, ReconstructRequest, ReconstructResponse, TrackV1
from app.services.kinematics import (
    BACKGROUND_LABEL,
    HIGGS_BOSON_LABEL,
    Z_BOSON_LABEL,
    Z_BOSON_MASS_GEV,
    classify_resonance,
    cylindrical_to_cartesian,
    delta_r,
    invariant_mass_gev,
    min_lepton_delta_r,
    normalize_energy_units,
    select_and_pair_4lep,
)


def _make_track(
    track_id: int,
    pdg_id: Literal[11, 13],
    charge: Literal[-1, 1],
    pt_gev: float,
    eta: float,
    phi: float,
) -> TrackV1:
    """Build a massless ultra-relativistic TrackV1 from cylindrical coordinates."""
    px, py, pz = cylindrical_to_cartesian(pt_gev, eta, phi)
    energy_gev = math.sqrt(px * px + py * py + pz * pz)
    particle: Literal["electron", "muon"] = "electron" if pdg_id == 11 else "muon"
    return TrackV1(
        track_id=track_id,
        pdg_id=pdg_id,
        particle=particle,
        charge=charge,
        pt_gev=pt_gev,
        eta=eta,
        phi=phi,
        energy_gev=energy_gev,
        px=px,
        py=py,
        pz=pz,
    )


def test_golden_z_boson_transverse_back_to_back() -> None:
    pt = 91.19 / 2.0
    mu_plus = _make_track(0, 13, 1, pt_gev=pt, eta=0.0, phi=0.0)
    mu_minus = _make_track(1, 13, -1, pt_gev=pt, eta=0.0, phi=math.pi)

    mass, label, is_valid = classify_resonance([mu_plus, mu_minus])

    assert is_valid is True
    assert mass == pytest.approx(91.19, abs=1e-2)
    assert label == Z_BOSON_LABEL


def test_golden_z_boson_longitudinally_boosted() -> None:
    target_mass = 91.19
    eta1, eta2 = 1.5, 0.3
    phi1, phi2 = 0.4, 0.4 + math.pi
    pt = target_mass / math.sqrt(2.0 * (math.cosh(eta1 - eta2) - math.cos(phi1 - phi2)))

    mu_plus = _make_track(0, 13, 1, pt_gev=pt, eta=eta1, phi=phi1)
    mu_minus = _make_track(1, 13, -1, pt_gev=pt, eta=eta2, phi=phi2)

    assert abs(mu_plus.pz) > 10.0
    assert abs(mu_minus.pz) > 5.0

    mass, label, is_valid = classify_resonance([mu_plus, mu_minus])

    assert is_valid is True
    assert mass == pytest.approx(91.19, abs=1e-2)
    assert label == Z_BOSON_LABEL


def test_golden_higgs_2e2mu_event() -> None:
    # Z1 (e+e-) at rest along x-axis: m12 = 91.1876 GeV
    # Z2 (mu+mu-) at rest along y-axis: m34 = 33.9124 GeV
    # Combined 4-lepton system at rest: m4l = 125.10 GeV
    pt_z1 = Z_BOSON_MASS_GEV / 2.0
    pt_z2 = (125.10 - Z_BOSON_MASS_GEV) / 2.0

    tracks = [
        _make_track(0, 11, 1, pt_gev=pt_z1, eta=0.0, phi=0.0),
        _make_track(1, 11, -1, pt_gev=pt_z1, eta=0.0, phi=math.pi),
        _make_track(2, 13, 1, pt_gev=pt_z2, eta=0.0, phi=math.pi / 2.0),
        _make_track(3, 13, -1, pt_gev=pt_z2, eta=0.0, phi=-math.pi / 2.0),
    ]

    pairing = select_and_pair_4lep(tracks)
    assert pairing is not None
    channel, (m12, m34) = pairing
    assert channel == "2e2mu"
    assert m12 == pytest.approx(Z_BOSON_MASS_GEV, abs=1e-2)
    assert m34 == pytest.approx(125.10 - Z_BOSON_MASS_GEV, abs=1e-2)

    mass, label, is_valid = classify_resonance(tracks)
    assert is_valid is True
    assert mass == pytest.approx(125.10, abs=1e-2)
    assert label == HIGGS_BOSON_LABEL

    event = CollisionEventV1(
        event_id="evt-golden-higgs-001",
        dataset_release="synthetic-v1",
        channel=channel,
        m4l_gev=mass,
        pair_masses_gev=[m12, m34],
        anomaly_score=0.0,
        is_anomaly=False,
        is_higgs_window=True,
        tracks=tracks,
    )
    assert event.channel == "2e2mu"


def test_4mu_pairing_disambiguation_selects_closest_to_z_mass() -> None:
    # Pairing A: (t0, t1) = 91.1876 GeV, (t2, t3) = 30.0 GeV  -> closest to Z
    # Pairing B: (t0, t3) = 36.984 GeV, (t2, t1) = 36.984 GeV  -> farther from Z
    t0 = _make_track(0, 13, 1, pt_gev=Z_BOSON_MASS_GEV / 2.0, eta=0.0, phi=0.0)
    t1 = _make_track(1, 13, -1, pt_gev=Z_BOSON_MASS_GEV / 2.0, eta=0.0, phi=math.pi)
    t2 = _make_track(2, 13, 1, pt_gev=15.0, eta=0.0, phi=math.pi / 2.0)
    t3 = _make_track(3, 13, -1, pt_gev=15.0, eta=0.0, phi=-math.pi / 2.0)

    # Scrambled input order so pairing A is not the trivial (0,1)+(2,3) split.
    pairing = select_and_pair_4lep([t0, t2, t1, t3])
    assert pairing is not None
    channel, (m12, m34) = pairing

    assert channel == "4mu"
    assert m12 == pytest.approx(Z_BOSON_MASS_GEV, abs=1e-2)
    assert m34 == pytest.approx(30.0, abs=1e-2)


def test_normalize_energy_units_mev_and_gev() -> None:
    pt_gev, e_gev, unit = normalize_energy_units(
        [45000.0, 32000.0, 18000.0, 12000.0],
        [60000.0, 41000.0, 22000.0, 15000.0],
    )
    assert unit == "MeV"
    assert pt_gev[0] == pytest.approx(45.0)
    assert e_gev == pytest.approx([60.0, 41.0, 22.0, 15.0])

    pt_same, e_same, unit_gev = normalize_energy_units(
        [45.0, 32.0, 18.0, 12.0],
        [60.0, 41.0, 22.0, 15.0],
    )
    assert unit_gev == "GeV"
    assert pt_same == [45.0, 32.0, 18.0, 12.0]
    assert e_same == [60.0, 41.0, 22.0, 15.0]


def test_delta_r_phi_wrap_around() -> None:
    dr = delta_r(0.0, 3.10, 0.0, -3.10)
    expected = 2.0 * math.pi - 6.20
    assert dr == pytest.approx(expected, abs=1e-12)
    assert dr < 0.1

    min_dr = min_lepton_delta_r([0.0, 0.0, 2.0], [3.10, -3.10, 0.0])
    assert min_dr == pytest.approx(expected, abs=1e-12)


def test_invariant_mass_clamps_negative_mass_squared() -> None:
    # Construct E^2 - p^2 strictly equal to -1e-12 (within IEEE 754 precision).
    e_val = math.sqrt(1.0 - 1e-12)
    assert e_val**2 - 1.0 < 0.0

    result = invariant_mass_gev([e_val], [1.0], [0.0], [0.0])
    assert result == 0.0


def test_invalid_charge_and_same_sign_pairs_rejected() -> None:
    # 2-track same-sign pair inside Z mass window must fail neutral OSSF check.
    same_sign_pair = [
        _make_track(0, 13, 1, pt_gev=45.6, eta=0.0, phi=0.0),
        _make_track(1, 13, 1, pt_gev=45.6, eta=0.0, phi=math.pi),
    ]
    mass_2, label_2, is_valid_2 = classify_resonance(same_sign_pair)
    assert mass_2 == pytest.approx(91.2, abs=1e-2)
    assert is_valid_2 is False
    assert label_2 == BACKGROUND_LABEL

    # 2-track opposite-flavor pair (e+ mu-) must fail same-flavor check.
    diff_flavor_pair = [
        _make_track(0, 11, 1, pt_gev=45.6, eta=0.0, phi=0.0),
        _make_track(1, 13, -1, pt_gev=45.6, eta=0.0, phi=math.pi),
    ]
    _, label_df, is_valid_df = classify_resonance(diff_flavor_pair)
    assert is_valid_df is False
    assert label_df == BACKGROUND_LABEL

    # 4-track non-zero net charge rejected even at Higgs mass.
    nonzero_charge_4 = [
        _make_track(0, 11, 1, pt_gev=45.6, eta=0.0, phi=0.0),
        _make_track(1, 11, 1, pt_gev=45.6, eta=0.0, phi=math.pi),
        _make_track(2, 13, 1, pt_gev=16.95, eta=0.0, phi=math.pi / 2.0),
        _make_track(3, 13, -1, pt_gev=16.95, eta=0.0, phi=-math.pi / 2.0),
    ]
    assert select_and_pair_4lep(nonzero_charge_4) is None
    _, label_4q, is_valid_4q = classify_resonance(nonzero_charge_4)
    assert is_valid_4q is False
    assert label_4q == BACKGROUND_LABEL

    # 4-track net-neutral but same-sign flavors (e+e+ mu-mu-) must fail OSSF pairing.
    same_sign_flavor_4 = [
        _make_track(0, 11, 1, pt_gev=45.6, eta=0.0, phi=0.0),
        _make_track(1, 11, 1, pt_gev=45.6, eta=0.0, phi=math.pi),
        _make_track(2, 13, -1, pt_gev=16.95, eta=0.0, phi=math.pi / 2.0),
        _make_track(3, 13, -1, pt_gev=16.95, eta=0.0, phi=-math.pi / 2.0),
    ]
    assert select_and_pair_4lep(same_sign_flavor_4) is None
    _, label_ssf, is_valid_ssf = classify_resonance(same_sign_flavor_4)
    assert is_valid_ssf is False
    assert label_ssf == BACKGROUND_LABEL


def test_pydantic_extra_forbid_and_validators() -> None:
    valid_track = _make_track(0, 11, -1, pt_gev=30.0, eta=0.2, phi=0.5)
    valid_track_data = valid_track.model_dump()

    with pytest.raises(ValidationError):
        TrackV1.model_validate({**valid_track_data, "unexpected_field": "boom"})

    with pytest.raises(ValidationError):
        TrackV1.model_validate({**valid_track_data, "pdg_id": 15})

    with pytest.raises(ValidationError):
        ReconstructRequest.model_validate(
            {"event_id": "evt-1", "track_ids": [0, 1], "extra_key": 123}
        )

    with pytest.raises(ValidationError):
        ReconstructRequest(event_id="evt-1", track_ids=[0, 0])

    with pytest.raises(ValidationError):
        ReconstructRequest(event_id="evt-1", track_ids=[0])

    with pytest.raises(ValidationError):
        ReconstructResponse.model_validate(
            {
                "invariant_mass_gev": 91.19,
                "resonance_label": Z_BOSON_LABEL,
                "is_valid_neutral_pair": True,
                "extra": "nope",
            }
        )

    valid_event_data = {
        "event_id": "evt-1",
        "dataset_release": "2025e-13tev-beta",
        "channel": "4e",
        "m4l_gev": 125.1,
        "pair_masses_gev": [91.2, 33.9],
        "anomaly_score": 0.1,
        "is_anomaly": False,
        "is_higgs_window": True,
        "tracks": [valid_track_data] * 4,
    }
    with pytest.raises(ValidationError):
        CollisionEventV1.model_validate({**valid_event_data, "extra_field": True})

    with pytest.raises(ValidationError):
        CollisionEventV1.model_validate({**valid_event_data, "pair_masses_gev": [91.2]})

    with pytest.raises(ValidationError):
        CollisionEventV1.model_validate(
            {**valid_event_data, "tracks": [valid_track_data] * 3}
        )
