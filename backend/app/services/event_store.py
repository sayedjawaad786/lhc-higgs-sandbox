"""Immutable in-memory event store and pure query/histogram helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from fastapi import Request
from pydantic import TypeAdapter

from app.schemas import (
    CollisionEventV1,
    EventListResponse,
    EventSummaryV1,
    HistogramBinV1,
    HistogramResponse,
)

EventChannel = Literal["4e", "4mu", "2e2mu"]
EventSortField = Literal["event_id", "m4l_gev", "anomaly_score"]
SortOrder = Literal["asc", "desc"]

_EVENT_LIST_ADAPTER: TypeAdapter[list[CollisionEventV1]] = TypeAdapter(list[CollisionEventV1])
_BIN_EPSILON = 1e-12


def _to_summary(event: CollisionEventV1) -> EventSummaryV1:
    return EventSummaryV1(
        event_id=event.event_id,
        dataset_release=event.dataset_release,
        channel=event.channel,
        m4l_gev=event.m4l_gev,
        pair_masses_gev=list(event.pair_masses_gev),
        anomaly_score=event.anomaly_score,
        is_anomaly=event.is_anomaly,
        is_higgs_window=event.is_higgs_window,
    )


class EventStore:
    """Immutable, validated collection of collision events indexed by event_id."""

    def __init__(self, events: Sequence[CollisionEventV1]) -> None:
        ordered = tuple(events)
        by_id: dict[str, CollisionEventV1] = {}
        for event in ordered:
            if event.event_id in by_id:
                raise ValueError(f"Duplicate event_id detected in cache: {event.event_id}")
            by_id[event.event_id] = event

        self._events: tuple[CollisionEventV1, ...] = ordered
        self._events_by_id: MappingProxyType[str, CollisionEventV1] = MappingProxyType(by_id)
        self._higgs_window_count = sum(1 for event in ordered if event.is_higgs_window)
        self._anomaly_count = sum(1 for event in ordered if event.is_anomaly)
        self._dataset_release = ordered[0].dataset_release if ordered else "unknown"

    @classmethod
    def from_json_file(cls, path: Path) -> EventStore:
        """Load and strictly validate CollisionEventV1 records from a JSON cache file."""
        if not path.is_file():
            raise FileNotFoundError(f"Events cache file not found: {path}")
        raw_bytes = path.read_bytes()
        events = _EVENT_LIST_ADAPTER.validate_json(raw_bytes)
        return cls(events)

    @property
    def event_count(self) -> int:
        return len(self._events)

    @property
    def dataset_release(self) -> str:
        return self._dataset_release

    @property
    def higgs_window_count(self) -> int:
        return self._higgs_window_count

    @property
    def anomaly_count(self) -> int:
        return self._anomaly_count

    def get_event(self, event_id: str) -> CollisionEventV1 | None:
        """Return a collision event by ID in O(1), or None if absent."""
        return self._events_by_id.get(event_id)

    def list_events(
        self,
        channel: EventChannel | None = None,
        higgs_only: bool = False,
        anomalies_only: bool = False,
        sort_by: EventSortField = "event_id",
        order: SortOrder = "asc",
        limit: int = 100,
        offset: int = 0,
    ) -> EventListResponse:
        """Filter, sort, and paginate lightweight event summaries."""
        filtered = [
            event
            for event in self._events
            if (channel is None or event.channel == channel)
            and (not higgs_only or event.is_higgs_window)
            and (not anomalies_only or event.is_anomaly)
        ]

        reverse = order == "desc"
        if sort_by == "m4l_gev":
            filtered.sort(key=lambda event: event.m4l_gev, reverse=reverse)
        elif sort_by == "anomaly_score":
            filtered.sort(key=lambda event: event.anomaly_score, reverse=reverse)
        else:
            filtered.sort(key=lambda event: event.event_id, reverse=reverse)

        total = len(filtered)
        page = filtered[offset : offset + limit]
        return EventListResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[_to_summary(event) for event in page],
        )

    def build_histogram(
        self,
        bin_width_gev: float = 2.5,
        min_gev: float = 50.0,
        max_gev: float = 300.0,
        anomalies_only: bool = False,
    ) -> HistogramResponse:
        """Aggregate event counts into fixed-width invariant-mass bins (GeV)."""
        if bin_width_gev <= 0.0:
            raise ValueError("bin_width_gev must be greater than zero")
        if max_gev <= min_gev:
            raise ValueError("max_gev must be greater than min_gev")

        span = max_gev - min_gev
        num_bins = max(1, math.ceil((span / bin_width_gev) - _BIN_EPSILON))

        counts = [0] * num_bins
        higgs_counts = [0] * num_bins
        anomaly_counts = [0] * num_bins

        for event in self._events:
            if anomalies_only and not event.is_anomaly:
                continue
            mass = event.m4l_gev
            if mass < min_gev or mass > max_gev:
                continue
            if mass == max_gev:
                index = num_bins - 1
            else:
                index = min(int((mass - min_gev) / bin_width_gev), num_bins - 1)
            counts[index] += 1
            if event.is_higgs_window:
                higgs_counts[index] += 1
            if event.is_anomaly:
                anomaly_counts[index] += 1

        bins = [
            HistogramBinV1(
                bin_start_gev=min_gev + idx * bin_width_gev,
                bin_end_gev=min(min_gev + (idx + 1) * bin_width_gev, max_gev),
                count=counts[idx],
                higgs_window_count=higgs_counts[idx],
                anomaly_count=anomaly_counts[idx],
            )
            for idx in range(num_bins)
        ]

        return HistogramResponse(
            bin_width_gev=bin_width_gev,
            min_gev=min_gev,
            max_gev=max_gev,
            total_events=sum(counts),
            higgs_window_total=sum(higgs_counts),
            anomaly_total=sum(anomaly_counts),
            bins=bins,
        )


def get_event_store(request: Request) -> EventStore:
    """FastAPI dependency returning the startup-loaded immutable EventStore."""
    store = getattr(request.app.state, "event_store", None)
    if store is None:
        raise RuntimeError("EventStore is not initialized on application state")
    if not isinstance(store, EventStore):
        raise TypeError(
            f"Expected EventStore on app.state.event_store, got {type(store).__name__}"
        )
    return store
