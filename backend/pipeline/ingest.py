"""Offline CERN ATLAS 13 TeV 4-lepton ingestion and ML anomaly scoring pipeline.

Runnable via:
    python -m pipeline.ingest   (from backend/)

Downloads open-data `.root` files over HTTPS via `httpx` (never XRootD `root://`),
normalizes energies to GeV, applies 4-lepton OSSF selection cuts using the pure
kinematics helpers in `app.services.kinematics`, scores anomalies deterministically
with `StandardScaler + IsolationForest(random_state=42, contamination=0.05)`,
validates every event against `CollisionEventV1`, and writes:
  - `data/processed/events_cache.json`
  - `data/processed/sample_1_event.json`
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import awkward as ak
import httpx
import numpy as np
import uproot
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.schemas import CollisionEventV1, TrackV1
from app.services.kinematics import (
    HIGGS_WINDOW_MAX_GEV,
    HIGGS_WINDOW_MIN_GEV,
    Z_WINDOW_MAX_GEV,
    Z_WINDOW_MIN_GEV,
    cylindrical_to_cartesian,
    invariant_mass_gev,
    min_lepton_delta_r,
    normalize_energy_units,
    select_and_pair_4lep,
)

# Disable atlasopenmagic remote update check before any import of the package.
os.environ.setdefault("ATLASOPENMAGIC_NO_UPDATE_CHECK", "1")

logger = logging.getLogger(__name__)

DATASET_RELEASE = "2025e-13tev-beta"
DATASET_KEY = "data"
DATASET_SKIM = "exactly4lep"

M4L_MIN_GEV = 50.0
M4L_MAX_GEV = 300.0

TARGET_MIN_EVENTS = 300
TARGET_MAX_EVENTS = 400
TARGET_MIN_HIGGS_EVENTS = 8
MAX_FILES_TO_READ = 5

ISOLATION_FOREST_RANDOM_STATE = 42
ISOLATION_FOREST_CONTAMINATION = 0.05

BASE_BRANCHES: tuple[str, ...] = (
    "lep_pt",
    "lep_eta",
    "lep_phi",
    "lep_charge",
    "lep_type",
)
ENERGY_BRANCH_CANDIDATES: tuple[str, ...] = ("lep_e", "lep_E")
OPTIONAL_ID_BRANCHES: tuple[str, ...] = ("eventNumber", "runNumber")

HTTP_TIMEOUT = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
DOWNLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"
EVENTS_CACHE_PATH = PROCESSED_DATA_DIR / "events_cache.json"
SAMPLE_EVENT_PATH = PROCESSED_DATA_DIR / "sample_1_event.json"


@dataclass(frozen=True)
class CandidateEvent:
    """Intermediate validated 4-lepton event prior to ML anomaly scoring."""

    event_id: str
    dataset_release: str
    channel: Literal["4e", "4mu", "2e2mu"]
    m4l_gev: float
    pair_masses_gev: tuple[float, float]
    tracks: list[TrackV1]
    min_delta_r: float

    @property
    def is_higgs_window(self) -> bool:
        return HIGGS_WINDOW_MIN_GEV <= self.m4l_gev <= HIGGS_WINDOW_MAX_GEV

    def feature_vector(self) -> list[float]:
        """Return the 8-element ML feature vector for IsolationForest scoring.

        Order: [sorted_desc(pt_1..pt_4), m4l_gev, m12_gev, m34_gev, min_delta_r].
        """
        sorted_pts = sorted((track.pt_gev for track in self.tracks), reverse=True)
        m12_gev, m34_gev = self.pair_masses_gev
        return [
            *sorted_pts,
            self.m4l_gev,
            m12_gev,
            m34_gev,
            self.min_delta_r,
        ]


@dataclass(frozen=True)
class ExtractionResult:
    """Output of extracting candidate 4-lepton events from a set of branch arrays."""

    candidates: list[CandidateEvent]
    detected_unit: Literal["GeV", "MeV"]
    events_scanned: int
    events_passed_cuts: int


@dataclass(frozen=True)
class IngestionSummary:
    """Summary statistics produced by a full pipeline ingestion run."""

    files_read: list[str]
    units_detected: dict[str, Literal["GeV", "MeV"]]
    total_events: int
    channel_counts: dict[str, int]
    higgs_window_count: int
    z_pair_count: int
    anomaly_count: int


def fetch_dataset_urls(
    release: str = DATASET_RELEASE,
    key: str = DATASET_KEY,
    skim: str = DATASET_SKIM,
) -> list[str]:
    """Fetch HTTPS open-data `.root` URLs from `atlasopenmagic`."""
    os.environ.setdefault("ATLASOPENMAGIC_NO_UPDATE_CHECK", "1")
    import atlasopenmagic as atom

    atom.set_release(release)
    raw_urls: list[str] = list(atom.get_urls(key, skim, protocol="https", cache=False))
    https_urls = [url for url in raw_urls if url.startswith("https://")]
    if not https_urls:
        raise RuntimeError(f"No HTTPS URLs returned for {release}/{key}/{skim}")
    return https_urls


def download_root_file(url: str, raw_dir: Path = RAW_DATA_DIR) -> Path:
    """Stream-download a `.root` file over HTTPS into `raw_dir`, reusing local cache.

    Never accepts XRootD (`root://`) URLs. Writes to a temporary `.part` file first
    and atomically renames on completion so interrupted downloads leave no corrupt file.
    """
    if not url.startswith("https://"):
        raise ValueError(f"Only HTTPS URLs are permitted (got: {url!r})")

    filename = url.rsplit("/", maxsplit=1)[-1]
    if not filename:
        raise ValueError(f"Cannot determine filename from URL: {url!r}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    local_path = raw_dir / filename
    if local_path.exists() and local_path.stat().st_size > 0:
        logger.info("Using cached ROOT file: %s", local_path)
        return local_path

    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    logger.info("Downloading %s -> %s", url, local_path)
    try:
        with (
            httpx.Client(timeout=HTTP_TIMEOUT, follow_redirects=True) as client,
            client.stream("GET", url) as response,
        ):
            response.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in response.iter_bytes(chunk_size=DOWNLOAD_CHUNK_BYTES):
                    fh.write(chunk)
        tmp_path.replace(local_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    logger.info("Downloaded %s (%d bytes)", local_path.name, local_path.stat().st_size)
    return local_path


def _open_event_tree(local_path: Path) -> tuple[Any, str]:
    """Open `:analysis` TTree, falling back to `:mini` only if `:analysis` is absent."""
    try:
        return (uproot.open(f"{local_path}:analysis"), "analysis")
    except uproot.KeyInFileError:
        logger.warning("Tree ':analysis' absent in %s; falling back to ':mini'", local_path.name)
        return (uproot.open(f"{local_path}:mini"), "mini")


def read_root_branches(local_path: Path) -> tuple[ak.Array, str]:
    """Read required 4-lepton branches from a cached `.root` file using Awkward Arrays."""
    tree, tree_name = _open_event_tree(local_path)
    try:
        available_keys = {key.split(";")[0] for key in tree.keys(recursive=False)}
        energy_branch: str | None = None
        for candidate in ENERGY_BRANCH_CANDIDATES:
            if candidate in available_keys:
                energy_branch = candidate
                break
        if energy_branch is None:
            raise KeyError(
                f"Neither 'lep_e' nor 'lep_E' found in {local_path.name}:{tree_name}"
            )

        branches_to_read = list(BASE_BRANCHES) + [energy_branch]
        for opt_branch in OPTIONAL_ID_BRANCHES:
            if opt_branch in available_keys:
                branches_to_read.append(opt_branch)

        logger.info("Reading %s:%s branches=%s", local_path.name, tree_name, branches_to_read)
        arrays: ak.Array = tree.arrays(branches_to_read, library="ak")
        return (arrays, energy_branch)
    finally:
        tree.close()


def _resolve_energy_branch(arrays: ak.Array, energy_branch: str | None) -> str:
    fields = set(ak.fields(arrays))
    if energy_branch is not None:
        if energy_branch not in fields:
            raise KeyError(f"Configured energy branch {energy_branch!r} not in array fields")
        return energy_branch
    for candidate in ENERGY_BRANCH_CANDIDATES:
        if candidate in fields:
            return candidate
    raise KeyError("Neither 'lep_e' nor 'lep_E' present in awkward array fields")


def _build_tracks(
    pt_vals: Sequence[float],
    eta_vals: Sequence[float],
    phi_vals: Sequence[float],
    energy_vals: Sequence[float],
    charge_vals: Sequence[int],
    type_vals: Sequence[int],
) -> list[TrackV1] | None:
    """Construct 4 validated `TrackV1` instances or return None if invalid."""
    tracks: list[TrackV1] = []
    for track_id in range(4):
        raw_pdg = abs(int(type_vals[track_id]))
        if raw_pdg == 11:
            pdg_id: Literal[11, 13] = 11
            particle: Literal["electron", "muon"] = "electron"
        elif raw_pdg == 13:
            pdg_id = 13
            particle = "muon"
        else:
            return None

        raw_charge = int(charge_vals[track_id])
        if raw_charge == -1:
            charge: Literal[-1, 1] = -1
        elif raw_charge == 1:
            charge = 1
        else:
            return None

        pt_gev = float(pt_vals[track_id])
        eta = float(eta_vals[track_id])
        phi = float(phi_vals[track_id])
        energy_gev = float(energy_vals[track_id])
        if not all(math.isfinite(v) for v in (pt_gev, eta, phi, energy_gev)):
            return None
        if pt_gev < 0.0 or energy_gev < 0.0:
            return None

        px, py, pz = cylindrical_to_cartesian(pt_gev, eta, phi)
        if not all(math.isfinite(v) for v in (px, py, pz)):
            return None

        tracks.append(
            TrackV1(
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
        )
    return tracks


def extract_events_from_arrays(
    arrays: ak.Array,
    *,
    source_label: str,
    dataset_release: str = DATASET_RELEASE,
    energy_branch: str | None = None,
    m4l_min_gev: float = M4L_MIN_GEV,
    m4l_max_gev: float = M4L_MAX_GEV,
    max_events: int | None = None,
) -> ExtractionResult:
    """Filter, unit-normalize, and extract 4-lepton `CandidateEvent` objects.

    Unit detection (MeV vs GeV) is computed once across all leptons in 4-lepton
    events using `normalize_energy_units` from `app.services.kinematics` so a single
    high-pT event cannot trigger false MeV rescaling.
    """
    resolved_energy = _resolve_energy_branch(arrays, energy_branch)
    events_scanned = len(arrays)
    if events_scanned == 0:
        logger.info("Unit decision for %s: GeV (0 events present)", source_label)
        return ExtractionResult(
            candidates=[],
            detected_unit="GeV",
            events_scanned=0,
            events_passed_cuts=0,
        )

    counts = ak.num(arrays["lep_pt"])
    four_lep_mask = counts == 4
    four_lep_arrays = arrays[four_lep_mask]
    n_four_lep = len(four_lep_arrays)
    if n_four_lep == 0:
        logger.info("Unit decision for %s: GeV (0 four-lepton events)", source_label)
        return ExtractionResult(
            candidates=[],
            detected_unit="GeV",
            events_scanned=events_scanned,
            events_passed_cuts=0,
        )

    flat_pt = ak.to_list(ak.flatten(four_lep_arrays["lep_pt"]))
    flat_energy = ak.to_list(ak.flatten(four_lep_arrays[resolved_energy]))
    pt_gev_flat, energy_gev_flat, detected_unit = normalize_energy_units(flat_pt, flat_energy)
    logger.info(
        "Unit decision for %s: detected %s (normalized %d lepton entries to GeV)",
        source_label,
        detected_unit,
        len(pt_gev_flat),
    )

    eta_events: list[list[float]] = ak.to_list(four_lep_arrays["lep_eta"])
    phi_events: list[list[float]] = ak.to_list(four_lep_arrays["lep_phi"])
    charge_events: list[list[int]] = ak.to_list(four_lep_arrays["lep_charge"])
    type_events: list[list[int]] = ak.to_list(four_lep_arrays["lep_type"])

    fields = set(ak.fields(four_lep_arrays))
    event_numbers: list[int] | None = (
        [int(v) for v in ak.to_list(four_lep_arrays["eventNumber"])]
        if "eventNumber" in fields
        else None
    )
    run_numbers: list[int] | None = (
        [int(v) for v in ak.to_list(four_lep_arrays["runNumber"])]
        if "runNumber" in fields
        else None
    )

    candidates: list[CandidateEvent] = []
    for idx in range(n_four_lep):
        if max_events is not None and len(candidates) >= max_events:
            break

        offset = idx * 4
        tracks = _build_tracks(
            pt_vals=pt_gev_flat[offset : offset + 4],
            eta_vals=eta_events[idx],
            phi_vals=phi_events[idx],
            energy_vals=energy_gev_flat[offset : offset + 4],
            charge_vals=charge_events[idx],
            type_vals=type_events[idx],
        )
        if tracks is None:
            continue

        selection = select_and_pair_4lep(tracks)
        if selection is None:
            continue

        channel, pair_masses = selection
        m4l_gev = invariant_mass_gev(
            [t.energy_gev for t in tracks],
            [t.px for t in tracks],
            [t.py for t in tracks],
            [t.pz for t in tracks],
        )
        if not (m4l_min_gev <= m4l_gev <= m4l_max_gev):
            continue

        min_dr = min_lepton_delta_r(
            [t.eta for t in tracks],
            [t.phi for t in tracks],
        )

        if event_numbers is not None and run_numbers is not None:
            event_id = f"atlas-{run_numbers[idx]}-{event_numbers[idx]}"
        elif event_numbers is not None:
            event_id = f"{source_label}-evt-{event_numbers[idx]}"
        else:
            event_id = f"{source_label}-{idx}"

        candidates.append(
            CandidateEvent(
                event_id=event_id,
                dataset_release=dataset_release,
                channel=channel,
                m4l_gev=m4l_gev,
                pair_masses_gev=pair_masses,
                tracks=tracks,
                min_delta_r=min_dr,
            )
        )

    return ExtractionResult(
        candidates=candidates,
        detected_unit=detected_unit,
        events_scanned=events_scanned,
        events_passed_cuts=len(candidates),
    )


def score_anomalies(candidates: Sequence[CandidateEvent]) -> list[CollisionEventV1]:
    """Score candidate events deterministically and return validated `CollisionEventV1` models.

    Fits `make_pipeline(StandardScaler(), IsolationForest(random_state=42, contamination=0.05))`
    on `[sorted_desc(pt_1..pt_4), m4l_gev, m12_gev, m34_gev, min_delta_r]`.

    `anomaly_score` is defined as `-decision_function(X)` so that **higher values
    indicate more anomalous events** (values > 0 correspond to `is_anomaly == True`).
    """
    if not candidates:
        return []

    features: NDArray[np.float64] = np.asarray(
        [candidate.feature_vector() for candidate in candidates],
        dtype=np.float64,
    )
    model = make_pipeline(
        StandardScaler(),
        IsolationForest(
            random_state=ISOLATION_FOREST_RANDOM_STATE,
            contamination=ISOLATION_FOREST_CONTAMINATION,
        ),
    )
    model.fit(features)
    raw_decision: NDArray[np.float64] = np.asarray(
        model.decision_function(features),
        dtype=np.float64,
    )
    predictions: NDArray[np.int64] = np.asarray(model.predict(features), dtype=np.int64)

    validated_events: list[CollisionEventV1] = []
    for candidate, decision_val, pred_val in zip(
        candidates, raw_decision, predictions, strict=True
    ):
        event = CollisionEventV1(
            event_id=candidate.event_id,
            dataset_release=candidate.dataset_release,
            channel=candidate.channel,
            m4l_gev=candidate.m4l_gev,
            pair_masses_gev=[candidate.pair_masses_gev[0], candidate.pair_masses_gev[1]],
            anomaly_score=float(-decision_val),
            is_anomaly=bool(int(pred_val) == -1),
            is_higgs_window=candidate.is_higgs_window,
            tracks=candidate.tracks,
        )
        validated_events.append(event)
    return validated_events


def write_processed_outputs(
    events: Sequence[CollisionEventV1],
    *,
    cache_path: Path = EVENTS_CACHE_PATH,
    sample_path: Path = SAMPLE_EVENT_PATH,
) -> CollisionEventV1:
    """Write validated events cache and first Higgs-window sample event to disk."""
    higgs_event = next((event for event in events if event.is_higgs_window), None)
    if higgs_event is None:
        raise RuntimeError(
            "No event found in the Higgs mass window "
            f"[{HIGGS_WINDOW_MIN_GEV}, {HIGGS_WINDOW_MAX_GEV}] GeV"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.parent.mkdir(parents=True, exist_ok=True)

    payload = [event.model_dump() for event in events]
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    sample_path.write_text(json.dumps(higgs_event.model_dump(), indent=2), encoding="utf-8")
    return higgs_event


def _deduplicate_event_ids(candidates: Sequence[CandidateEvent]) -> list[CandidateEvent]:
    """Ensure every candidate event carries a unique `event_id`."""
    seen: Counter[str] = Counter()
    unique: list[CandidateEvent] = []
    for candidate in candidates:
        seen[candidate.event_id] += 1
        occurrence = seen[candidate.event_id]
        if occurrence == 1:
            unique.append(candidate)
        else:
            unique.append(
                CandidateEvent(
                    event_id=f"{candidate.event_id}-{occurrence}",
                    dataset_release=candidate.dataset_release,
                    channel=candidate.channel,
                    m4l_gev=candidate.m4l_gev,
                    pair_masses_gev=candidate.pair_masses_gev,
                    tracks=candidate.tracks,
                    min_delta_r=candidate.min_delta_r,
                )
            )
    return unique


def run_ingestion(
    *,
    urls: Sequence[str] | None = None,
    raw_dir: Path = RAW_DATA_DIR,
    cache_path: Path = EVENTS_CACHE_PATH,
    sample_path: Path = SAMPLE_EVENT_PATH,
) -> IngestionSummary:
    """Execute end-to-end CERN ATLAS ingestion, ML scoring, and output generation."""
    source_urls = list(urls) if urls is not None else fetch_dataset_urls()

    collected: list[CandidateEvent] = []
    files_read: list[str] = []
    units_detected: dict[str, Literal["GeV", "MeV"]] = {}
    higgs_count = 0

    for url in source_urls[:MAX_FILES_TO_READ]:
        remaining = TARGET_MAX_EVENTS - len(collected)
        if remaining <= 0:
            break

        local_path = download_root_file(url, raw_dir=raw_dir)
        arrays, energy_branch = read_root_branches(local_path)
        result = extract_events_from_arrays(
            arrays,
            source_label=local_path.stem,
            energy_branch=energy_branch,
            max_events=remaining,
        )

        files_read.append(local_path.name)
        units_detected[local_path.name] = result.detected_unit
        collected.extend(result.candidates)
        higgs_count += sum(1 for cand in result.candidates if cand.is_higgs_window)

        logger.info(
            "Processed %s: scanned=%d passed=%d cumulative=%d higgs_window=%d",
            local_path.name,
            result.events_scanned,
            result.events_passed_cuts,
            len(collected),
            higgs_count,
        )

        if len(collected) >= TARGET_MIN_EVENTS and higgs_count >= TARGET_MIN_HIGGS_EVENTS:
            break

    if not collected:
        raise RuntimeError("No valid 4-lepton events extracted from dataset files")

    unique_candidates = _deduplicate_event_ids(collected)
    validated_events = score_anomalies(unique_candidates)
    write_processed_outputs(
        validated_events,
        cache_path=cache_path,
        sample_path=sample_path,
    )

    channel_counter = Counter(event.channel for event in validated_events)
    z_pair_count = sum(
        1
        for event in validated_events
        if any(Z_WINDOW_MIN_GEV <= mass <= Z_WINDOW_MAX_GEV for mass in event.pair_masses_gev)
    )
    anomaly_count = sum(1 for event in validated_events if event.is_anomaly)
    final_higgs_count = sum(1 for event in validated_events if event.is_higgs_window)

    return IngestionSummary(
        files_read=files_read,
        units_detected=units_detected,
        total_events=len(validated_events),
        channel_counts={
            "4e": channel_counter.get("4e", 0),
            "4mu": channel_counter.get("4mu", 0),
            "2e2mu": channel_counter.get("2e2mu", 0),
        },
        higgs_window_count=final_higgs_count,
        z_pair_count=z_pair_count,
        anomaly_count=anomaly_count,
    )


def _format_summary(summary: IngestionSummary) -> str:
    unit_list = ", ".join(f"{name}={unit}" for name, unit in summary.units_detected.items())
    return "\n".join(
        [
            "=== CERN ATLAS 13 TeV Ingestion Summary ===",
            f"Files read ({len(summary.files_read)}): {', '.join(summary.files_read)}",
            f"Units detected: {unit_list}",
            f"Total valid events: {summary.total_events}",
            (
                "Channels: "
                f"4e={summary.channel_counts['4e']}, "
                f"4mu={summary.channel_counts['4mu']}, "
                f"2e2mu={summary.channel_counts['2e2mu']}"
            ),
            f"Higgs-window events [120, 130] GeV: {summary.higgs_window_count}",
            f"Events with Z-window pair [81, 101] GeV: {summary.z_pair_count}",
            f"Anomaly count (is_anomaly=True): {summary.anomaly_count}",
        ]
    )


def main() -> None:
    """CLI entry point for `python -m pipeline.ingest`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    summary = run_ingestion()
    print(_format_summary(summary))


if __name__ == "__main__":
    main()
