"""Strict Pydantic v2 schemas aligned with contracts/event_schema.v1.json."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TrackV1(BaseModel):
    """Single reconstructed lepton track in GeV natural units (c = 1)."""

    model_config = ConfigDict(extra="forbid")

    track_id: int
    pdg_id: Literal[11, 13]
    particle: Literal["electron", "muon"]
    charge: Literal[-1, 1]
    pt_gev: float
    eta: float
    phi: float
    energy_gev: float
    px: float
    py: float
    pz: float


class CollisionEventV1(BaseModel):
    """Processed 4-lepton collision event payload matching event_schema.v1.json."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    dataset_release: str
    channel: Literal["4e", "4mu", "2e2mu"]
    m4l_gev: float
    pair_masses_gev: list[float] = Field(min_length=2, max_length=2)
    anomaly_score: float
    is_anomaly: bool
    is_higgs_window: bool
    tracks: list[TrackV1] = Field(min_length=4, max_length=4)


class ReconstructRequest(BaseModel):
    """Request payload for invariant-mass reconstruction of selected tracks."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    track_ids: list[int] = Field(min_length=2, max_length=4)

    @field_validator("track_ids")
    @classmethod
    def validate_unique_track_ids(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("track_ids must contain unique identifiers")
        return value


class ReconstructResponse(BaseModel):
    """Response payload for invariant-mass reconstruction and resonance labeling."""

    model_config = ConfigDict(extra="forbid")

    invariant_mass_gev: float
    resonance_label: str
    is_valid_neutral_pair: bool


class HealthResponse(BaseModel):
    """Service health summary reflecting the loaded event cache."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    event_count: int
    dataset_release: str
    higgs_window_count: int
    anomaly_count: int


class EventSummaryV1(BaseModel):
    """Lightweight event metadata payload without track vectors for list endpoints."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    dataset_release: str
    channel: Literal["4e", "4mu", "2e2mu"]
    m4l_gev: float
    pair_masses_gev: list[float] = Field(min_length=2, max_length=2)
    anomaly_score: float
    is_anomaly: bool
    is_higgs_window: bool


class EventListResponse(BaseModel):
    """Paginated response wrapper for event summaries."""

    model_config = ConfigDict(extra="forbid")

    total: int
    limit: int
    offset: int
    items: list[EventSummaryV1]


class HistogramBinV1(BaseModel):
    """Single invariant-mass histogram bin with resonance and anomaly breakdowns."""

    model_config = ConfigDict(extra="forbid")

    bin_start_gev: float
    bin_end_gev: float
    count: int
    higgs_window_count: int
    anomaly_count: int


class HistogramResponse(BaseModel):
    """Pre-binned invariant-mass distribution across a requested GeV window."""

    model_config = ConfigDict(extra="forbid")

    bin_width_gev: float
    min_gev: float
    max_gev: float
    total_events: int
    higgs_window_total: int
    anomaly_total: int
    bins: list[HistogramBinV1]
