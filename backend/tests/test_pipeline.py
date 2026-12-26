"""Offline unit tests for the CERN ATLAS ingestion and ML anomaly pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import awkward as ak
import pytest

from app.schemas import CollisionEventV1
from app.services.kinematics import (
    HIGGS_WINDOW_MAX_GEV,
    HIGGS_WINDOW_MIN_GEV,
    Z_WINDOW_MAX_GEV,
    Z_WINDOW_MIN_GEV,
)
from pipeline.ingest import (
    DATASET_RELEASE,
    EVENTS_CACHE_PATH,
    SAMPLE_EVENT_PATH,
    extract_events_from_arrays,
    score_anomalies,
)


def _make_on_shell_higgs_event_gev() -> dict[str, list[float | int]]:
    """Construct a synthetic 2e2mu event with m4l ~= 125 GeV and one Z pair ~= 91.2 GeV."""
    # e+ e- back-to-back in transverse plane with pT = 45.6 GeV -> m(ee) ~= 91.2 GeV
    # mu+ mu- back-to-back along y with pT = 16.9 GeV -> m(mumu) ~= 33.8 GeV
    # Total invariant mass = 91.2 + 33.8 = 125.0 GeV (at rest in lab frame)
    return {
        "lep_pt": [45.6, 45.6, 16.9, 16.9],
        "lep_eta": [0.0, 0.0, 0.0, 0.0],
        "lep_phi": [0.0, math.pi, math.pi / 2.0, -math.pi / 2.0],
        "lep_e": [45.6, 45.6, 16.9, 16.9],
        "lep_charge": [-1, 1, -1, 1],
        "lep_type": [11, 11, 13, 13],
    }


def _make_z_4mu_event_gev(scale: float = 1.0) -> dict[str, list[float | int]]:
    """Construct a synthetic 4mu event with tunable mass scale (default m4l ~= 91.2 GeV)."""
    pt = 22.8 * scale
    return {
        "lep_pt": [pt, pt, pt, pt],
        "lep_eta": [0.0, 0.0, 0.0, 0.0],
        "lep_phi": [0.0, math.pi, math.pi / 2.0, -math.pi / 2.0],
        "lep_e": [pt, pt, pt, pt],
        "lep_charge": [-1, 1, -1, 1],
        "lep_type": [13, 13, 13, 13],
    }


def _build_awkward(
    events: list[dict[str, list[float | int]]],
    *,
    energy_branch: str = "lep_e",
    include_ids: bool = True,
) -> ak.Array:
    data: dict[str, list[Any]] = {
        "lep_pt": [e["lep_pt"] for e in events],
        "lep_eta": [e["lep_eta"] for e in events],
        "lep_phi": [e["lep_phi"] for e in events],
        energy_branch: [e["lep_e"] for e in events],
        "lep_charge": [e["lep_charge"] for e in events],
        "lep_type": [e["lep_type"] for e in events],
    }
    if include_ids:
        data["runNumber"] = [300000 + i for i in range(len(events))]
        data["eventNumber"] = [1000 + i for i in range(len(events))]
    return ak.Array(data)


def test_extract_normalizes_mev_and_filters_invalid_events() -> None:
    valid_higgs_mev = _make_on_shell_higgs_event_gev()
    valid_higgs_mev["lep_pt"] = [float(v) * 1000.0 for v in valid_higgs_mev["lep_pt"]]
    valid_higgs_mev["lep_e"] = [float(v) * 1000.0 for v in valid_higgs_mev["lep_e"]]

    invalid_charge = _make_on_shell_higgs_event_gev()
    invalid_charge["lep_pt"] = [float(v) * 1000.0 for v in invalid_charge["lep_pt"]]
    invalid_charge["lep_e"] = [float(v) * 1000.0 for v in invalid_charge["lep_e"]]
    invalid_charge["lep_charge"] = [1, 1, -1, 1]

    invalid_multiplicity: dict[str, list[float | int]] = {
        "lep_pt": [45000.0, 45000.0, 20000.0],
        "lep_eta": [0.0, 0.0, 0.0],
        "lep_phi": [0.0, math.pi, 1.0],
        "lep_e": [45000.0, 45000.0, 20000.0],
        "lep_charge": [-1, 1, -1],
        "lep_type": [11, 11, 13],
    }

    non_ossf = _make_on_shell_higgs_event_gev()
    non_ossf["lep_pt"] = [float(v) * 1000.0 for v in non_ossf["lep_pt"]]
    non_ossf["lep_e"] = [float(v) * 1000.0 for v in non_ossf["lep_e"]]
    non_ossf["lep_charge"] = [1, 1, -1, -1]

    out_of_mass_range = _make_z_4mu_event_gev(scale=0.3)  # ~27.4 GeV < 50 GeV
    out_of_mass_range["lep_pt"] = [float(v) * 1000.0 for v in out_of_mass_range["lep_pt"]]
    out_of_mass_range["lep_e"] = [float(v) * 1000.0 for v in out_of_mass_range["lep_e"]]

    arrays = _build_awkward(
        [valid_higgs_mev, invalid_charge, invalid_multiplicity, non_ossf, out_of_mass_range]
    )
    result = extract_events_from_arrays(arrays, source_label="synthetic_mev")

    assert result.detected_unit == "MeV"
    assert result.events_scanned == 5
    assert result.events_passed_cuts == 1

    cand = result.candidates[0]
    assert cand.event_id == "atlas-300000-1000"
    assert cand.channel == "2e2mu"
    assert cand.m4l_gev == pytest.approx(125.0, abs=1e-6)
    assert cand.pair_masses_gev[0] == pytest.approx(91.2, abs=1e-6)
    assert cand.pair_masses_gev[1] == pytest.approx(33.8, abs=1e-6)
    assert cand.is_higgs_window is True


def test_extract_gev_passthrough_and_lep_e_uppercase_fallback() -> None:
    events = [_make_z_4mu_event_gev(scale=1.0), _make_on_shell_higgs_event_gev()]
    arrays = _build_awkward(events, energy_branch="lep_E", include_ids=False)

    result = extract_events_from_arrays(arrays, source_label="synthetic_gev")

    assert result.detected_unit == "GeV"
    assert result.events_passed_cuts == 2
    assert result.candidates[0].event_id == "synthetic_gev-0"
    assert result.candidates[0].channel == "4mu"
    assert result.candidates[0].m4l_gev == pytest.approx(91.2, abs=1e-6)
    assert result.candidates[1].channel == "2e2mu"
    assert result.candidates[1].is_higgs_window is True


def test_score_anomalies_is_deterministic_and_schema_compliant() -> None:
    nominal_events = [
        _make_z_4mu_event_gev(scale=1.0 + 0.005 * (i % 5 - 2)) for i in range(29)
    ]
    outlier_event = _make_z_4mu_event_gev(scale=3.0)  # m4l ~= 273.6 GeV
    arrays = _build_awkward([*nominal_events, outlier_event])

    extracted = extract_events_from_arrays(arrays, source_label="ml_test")
    assert len(extracted.candidates) == 30

    scored_first = score_anomalies(extracted.candidates)
    scored_second = score_anomalies(extracted.candidates)

    assert len(scored_first) == 30
    for first, second in zip(scored_first, scored_second, strict=True):
        validated = CollisionEventV1.model_validate(first.model_dump())
        assert validated == second
        assert first.anomaly_score == second.anomaly_score
        assert first.is_anomaly == second.is_anomaly

    outlier_scored = scored_first[-1]
    nominal_max_score = max(ev.anomaly_score for ev in scored_first[:-1])
    assert outlier_scored.anomaly_score > nominal_max_score
    assert outlier_scored.is_anomaly is True


def test_score_anomalies_empty_input() -> None:
    assert score_anomalies([]) == []


def test_processed_cache_and_sample_event_schema() -> None:
    if not EVENTS_CACHE_PATH.exists() or not SAMPLE_EVENT_PATH.exists():
        pytest.skip("Processed cache files not generated yet; run `python -m pipeline.ingest`.")

    raw_cache = json.loads(Path(EVENTS_CACHE_PATH).read_text(encoding="utf-8"))
    assert isinstance(raw_cache, list)
    assert len(raw_cache) > 0

    events = [CollisionEventV1.model_validate(item) for item in raw_cache]
    assert all(event.dataset_release == DATASET_RELEASE for event in events)
    assert any(HIGGS_WINDOW_MIN_GEV <= event.m4l_gev <= HIGGS_WINDOW_MAX_GEV for event in events)
    assert any(
        Z_WINDOW_MIN_GEV <= mass <= Z_WINDOW_MAX_GEV
        for event in events
        for mass in event.pair_masses_gev
    )

    raw_sample = json.loads(Path(SAMPLE_EVENT_PATH).read_text(encoding="utf-8"))
    sample_event = CollisionEventV1.model_validate(raw_sample)
    assert sample_event.is_higgs_window is True
    assert HIGGS_WINDOW_MIN_GEV <= sample_event.m4l_gev <= HIGGS_WINDOW_MAX_GEV
