"""Unit and integration tests for the stateless FastAPI service."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import pytest
from fastapi.testclient import TestClient

from app.config import DEFAULT_EVENTS_CACHE_PATH, Settings
from app.main import create_app
from app.schemas import CollisionEventV1, TrackV1
from app.services.kinematics import (
    HIGGS_BOSON_LABEL,
    Z_BOSON_LABEL,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAMPLE_EVENT_PATH = _REPO_ROOT / "data" / "processed" / "sample_1_event.json"


def _make_track(
    track_id: int,
    pdg_id: Literal[11, 13],
    charge: Literal[-1, 1],
    pt_gev: float,
    phi: float,
) -> TrackV1:
    particle: Literal["electron", "muon"] = "electron" if pdg_id == 11 else "muon"
    px = pt_gev * math.cos(phi)
    py = pt_gev * math.sin(phi)
    return TrackV1(
        track_id=track_id,
        pdg_id=pdg_id,
        particle=particle,
        charge=charge,
        pt_gev=pt_gev,
        eta=0.0,
        phi=phi,
        energy_gev=pt_gev,
        px=px,
        py=py,
        pz=0.0,
    )


def _build_fixture_events() -> list[CollisionEventV1]:
    sample_data = json.loads(_SAMPLE_EVENT_PATH.read_text(encoding="utf-8"))
    higgs_event = CollisionEventV1.model_validate(sample_data)

    z_event = CollisionEventV1(
        event_id="synth-z-4mu",
        dataset_release=higgs_event.dataset_release,
        channel="4mu",
        m4l_gev=151.2,
        pair_masses_gev=[91.2, 60.0],
        anomaly_score=0.42,
        is_anomaly=True,
        is_higgs_window=False,
        tracks=[
            _make_track(0, 13, 1, 45.6, 0.0),
            _make_track(1, 13, -1, 45.6, math.pi),
            _make_track(2, 13, 1, 30.0, math.pi / 2.0),
            _make_track(3, 13, -1, 30.0, -math.pi / 2.0),
        ],
    )

    bg_event = CollisionEventV1(
        event_id="synth-bg-4e",
        dataset_release=higgs_event.dataset_release,
        channel="4e",
        m4l_gev=80.0,
        pair_masses_gev=[40.0, 40.0],
        anomaly_score=-0.25,
        is_anomaly=False,
        is_higgs_window=False,
        tracks=[
            _make_track(0, 11, 1, 20.0, 0.0),
            _make_track(1, 11, -1, 20.0, math.pi),
            _make_track(2, 11, 1, 20.0, math.pi / 2.0),
            _make_track(3, 11, -1, 20.0, -math.pi / 2.0),
        ],
    )

    high_mass_event = CollisionEventV1(
        event_id="synth-high-4mu",
        dataset_release=higgs_event.dataset_release,
        channel="4mu",
        m4l_gev=350.0,
        pair_masses_gev=[175.0, 175.0],
        anomaly_score=0.88,
        is_anomaly=True,
        is_higgs_window=False,
        tracks=[
            _make_track(0, 13, 1, 87.5, 0.0),
            _make_track(1, 13, -1, 87.5, math.pi),
            _make_track(2, 13, 1, 87.5, math.pi / 2.0),
            _make_track(3, 13, -1, 87.5, -math.pi / 2.0),
        ],
    )

    return [higgs_event, z_event, bg_event, high_mass_event]


@pytest.fixture
def fixture_cache_path(tmp_path: Path) -> Path:
    cache_path = tmp_path / "events_cache.json"
    events = [event.model_dump() for event in _build_fixture_events()]
    cache_path.write_text(json.dumps(events), encoding="utf-8")
    return cache_path


def test_startup_raises_on_missing_cache(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    app = create_app(Settings(events_cache_path=missing))
    with pytest.raises(RuntimeError, match="missing event cache"), TestClient(app):
        pass


def test_health_against_fixture(fixture_cache_path: Path) -> None:
    app = create_app(Settings(events_cache_path=fixture_cache_path))
    with TestClient(app) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["event_count"] == 4
    assert body["higgs_window_count"] == 1
    assert body["anomaly_count"] == 2
    assert body["dataset_release"] == "2025e-13tev-beta"


def test_list_events_filtering_sorting_pagination(fixture_cache_path: Path) -> None:
    app = create_app(Settings(events_cache_path=fixture_cache_path))
    with TestClient(app) as client:
        all_resp = client.get("/api/events")
        assert all_resp.status_code == 200
        all_body = all_resp.json()
        assert all_body["total"] == 4
        assert all_body["limit"] == 100
        assert all_body["offset"] == 0
        assert all("tracks" not in item for item in all_body["items"])

        chan_resp = client.get("/api/events", params={"channel": "4mu"})
        assert chan_resp.status_code == 200
        assert chan_resp.json()["total"] == 2
        assert {item["event_id"] for item in chan_resp.json()["items"]} == {
            "synth-z-4mu",
            "synth-high-4mu",
        }

        higgs_resp = client.get("/api/events", params={"higgs_only": True})
        assert higgs_resp.status_code == 200
        assert higgs_resp.json()["total"] == 1
        assert higgs_resp.json()["items"][0]["is_higgs_window"] is True

        anom_resp = client.get("/api/events", params={"anomalies_only": True})
        assert anom_resp.status_code == 200
        assert anom_resp.json()["total"] == 2
        assert all(item["is_anomaly"] for item in anom_resp.json()["items"])

        m4l_sorted = client.get("/api/events", params={"sort_by": "m4l_gev", "order": "desc"})
        assert m4l_sorted.status_code == 200
        m4l_ids = [item["event_id"] for item in m4l_sorted.json()["items"]]
        assert m4l_ids == [
            "synth-high-4mu",
            "synth-z-4mu",
            "atlas-276262-82362474",
            "synth-bg-4e",
        ]

        anom_sorted = client.get(
            "/api/events",
            params={"sort_by": "anomaly_score", "order": "desc", "limit": 2, "offset": 1},
        )
        assert anom_sorted.status_code == 200
        page_body = anom_sorted.json()
        assert page_body["total"] == 4
        assert page_body["limit"] == 2
        assert page_body["offset"] == 1
        assert [item["event_id"] for item in page_body["items"]] == [
            "synth-z-4mu",
            "atlas-276262-82362474",
        ]


def test_histogram_route_precedence_and_counts(fixture_cache_path: Path) -> None:
    app = create_app(Settings(events_cache_path=fixture_cache_path))
    with TestClient(app) as client:
        resp = client.get(
            "/api/events/histogram",
            params={"bin_width_gev": 2.5, "min_gev": 50.0, "max_gev": 300.0},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["bins"]) == 100
        assert body["total_events"] == 3
        assert body["higgs_window_total"] == 1
        assert body["anomaly_total"] == 1
        assert sum(b["count"] for b in body["bins"]) == body["total_events"]
        assert sum(b["higgs_window_count"] for b in body["bins"]) == body["higgs_window_total"]
        assert sum(b["anomaly_count"] for b in body["bins"]) == body["anomaly_total"]

        anom_resp = client.get(
            "/api/events/histogram",
            params={"bin_width_gev": 5.0, "anomalies_only": True},
        )
        assert anom_resp.status_code == 200
        anom_body = anom_resp.json()
        assert anom_body["total_events"] == 1
        assert anom_body["anomaly_total"] == 1
        assert sum(b["count"] for b in anom_body["bins"]) == 1

        bad_range = client.get(
            "/api/events/histogram",
            params={"min_gev": 200.0, "max_gev": 100.0},
        )
        assert bad_range.status_code == 400


def test_get_event_detail_and_404(fixture_cache_path: Path) -> None:
    app = create_app(Settings(events_cache_path=fixture_cache_path))
    with TestClient(app) as client:
        ok_resp = client.get("/api/events/atlas-276262-82362474")
        assert ok_resp.status_code == 200
        event = CollisionEventV1.model_validate(ok_resp.json())
        assert event.channel == "2e2mu"
        assert len(event.tracks) == 4

        missing_resp = client.get("/api/events/nonexistent-event")
        assert missing_resp.status_code == 404


def test_reconstruct_endpoint(fixture_cache_path: Path) -> None:
    app = create_app(Settings(events_cache_path=fixture_cache_path))
    with TestClient(app) as client:
        higgs_resp = client.post(
            "/api/reconstruct",
            json={"event_id": "atlas-276262-82362474", "track_ids": [0, 1, 2, 3]},
        )
        assert higgs_resp.status_code == 200
        higgs_body = higgs_resp.json()
        assert higgs_body["resonance_label"] == HIGGS_BOSON_LABEL
        assert higgs_body["is_valid_neutral_pair"] is True
        assert 120.0 <= higgs_body["invariant_mass_gev"] <= 130.0

        z_resp = client.post(
            "/api/reconstruct",
            json={"event_id": "synth-z-4mu", "track_ids": [0, 1]},
        )
        assert z_resp.status_code == 200
        z_body = z_resp.json()
        assert z_body["resonance_label"] == Z_BOSON_LABEL
        assert z_body["is_valid_neutral_pair"] is True
        assert z_body["invariant_mass_gev"] == pytest.approx(91.2, abs=1e-6)

        missing_event = client.post(
            "/api/reconstruct",
            json={"event_id": "unknown-id", "track_ids": [0, 1]},
        )
        assert missing_event.status_code == 404

        invalid_track = client.post(
            "/api/reconstruct",
            json={"event_id": "synth-z-4mu", "track_ids": [0, 99]},
        )
        assert invalid_track.status_code == 400

        duplicate_tracks = client.post(
            "/api/reconstruct",
            json={"event_id": "synth-z-4mu", "track_ids": [0, 0]},
        )
        assert duplicate_tracks.status_code == 422

        extra_field = client.post(
            "/api/reconstruct",
            json={"event_id": "synth-z-4mu", "track_ids": [0, 1], "unexpected": True},
        )
        assert extra_field.status_code == 422


def test_cors_allows_dev_origin_and_rejects_untrusted(fixture_cache_path: Path) -> None:
    app = create_app(Settings(events_cache_path=fixture_cache_path))
    with TestClient(app) as client:
        allowed_preflight = client.options(
            "/api/events",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert allowed_preflight.status_code == 200
        assert allowed_preflight.headers.get("access-control-allow-origin") == (
            "http://localhost:5173"
        )

        allowed_get = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert allowed_get.status_code == 200
        assert allowed_get.headers.get("access-control-allow-origin") == "http://localhost:5173"

        untrusted_get = client.get("/api/health", headers={"Origin": "https://evil.example"})
        assert untrusted_get.status_code == 200
        assert "access-control-allow-origin" not in untrusted_get.headers

        untrusted_preflight = client.options(
            "/api/events",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert "access-control-allow-origin" not in untrusted_preflight.headers


def test_health_integration_real_cache() -> None:
    assert DEFAULT_EVENTS_CACHE_PATH.is_file(), "Real events_cache.json must exist"
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["event_count"] == 400
    assert body["higgs_window_count"] >= 1
    assert body["anomaly_count"] >= 1


def test_static_frontend_serving_and_api_404_precedence(
    fixture_cache_path: Path,
    tmp_path: Path,
) -> None:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><body>LHC Sandbox</body></html>",
        encoding="utf-8",
    )
    (dist_dir / "favicon.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"></svg>',
        encoding="utf-8",
    )
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    app = create_app(
        Settings(
            events_cache_path=fixture_cache_path,
            frontend_dist_dir=dist_dir,
        )
    )
    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        assert "LHC Sandbox" in index_resp.text

        asset_resp = client.get("/assets/app.js")
        assert asset_resp.status_code == 200
        assert "console.log('ok');" in asset_resp.text

        favicon_resp = client.get("/favicon.svg")
        assert favicon_resp.status_code == 200

        missing_api = client.get("/api/events/does-not-exist")
        assert missing_api.status_code == 404
        assert "application/json" in missing_api.headers["content-type"]
        assert isinstance(missing_api.json().get("detail"), str)
