"""Event listing, pre-binned histogram, and detail routers."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.schemas import CollisionEventV1, EventListResponse, HistogramResponse
from app.services.event_store import (
    EventChannel,
    EventSortField,
    EventStore,
    SortOrder,
    get_event_store,
)

router = APIRouter(prefix="/api/events", tags=["events"])


@router.get("", response_model=EventListResponse)
def list_events(
    store: Annotated[EventStore, Depends(get_event_store)],
    channel: EventChannel | None = None,
    higgs_only: bool = False,
    anomalies_only: bool = False,
    sort_by: EventSortField = "event_id",
    order: SortOrder = "asc",
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> EventListResponse:
    """Return paginated lightweight summaries of cached 4-lepton events."""
    return store.list_events(
        channel=channel,
        higgs_only=higgs_only,
        anomalies_only=anomalies_only,
        sort_by=sort_by,
        order=order,
        limit=limit,
        offset=offset,
    )


@router.get("/histogram", response_model=HistogramResponse)
def get_histogram(
    store: Annotated[EventStore, Depends(get_event_store)],
    bin_width_gev: Annotated[float, Query(ge=0.5, le=20.0)] = 2.5,
    min_gev: float = 50.0,
    max_gev: float = 300.0,
    anomalies_only: bool = False,
) -> HistogramResponse:
    """Return a pre-binned invariant-mass distribution across [min_gev, max_gev]."""
    if max_gev <= min_gev:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="max_gev must be greater than min_gev",
        )
    return store.build_histogram(
        bin_width_gev=bin_width_gev,
        min_gev=min_gev,
        max_gev=max_gev,
        anomalies_only=anomalies_only,
    )


@router.get("/{event_id}", response_model=CollisionEventV1)
def get_event_detail(
    event_id: str,
    store: Annotated[EventStore, Depends(get_event_store)],
) -> CollisionEventV1:
    """Return the full CollisionEventV1 payload including lepton tracks."""
    event = store.get_event(event_id)
    if event is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Event '{event_id}' not found",
        )
    return event
