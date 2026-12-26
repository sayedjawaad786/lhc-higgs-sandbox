"""Interactive invariant-mass reconstruction router."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas import ReconstructRequest, ReconstructResponse
from app.services.event_store import EventStore, get_event_store
from app.services.kinematics import classify_resonance

router = APIRouter(prefix="/api", tags=["reconstruct"])


@router.post("/reconstruct", response_model=ReconstructResponse)
def reconstruct_invariant_mass(
    payload: ReconstructRequest,
    store: Annotated[EventStore, Depends(get_event_store)],
) -> ReconstructResponse:
    """Reconstruct invariant mass and classify resonance for selected tracks."""
    event = store.get_event(payload.event_id)
    if event is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Event '{payload.event_id}' not found",
        )

    tracks_by_id = {track.track_id: track for track in event.tracks}
    missing_ids = [track_id for track_id in payload.track_ids if track_id not in tracks_by_id]
    if missing_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid track_id(s) for event '{payload.event_id}': {missing_ids}",
        )

    selected_tracks = [tracks_by_id[track_id] for track_id in payload.track_ids]
    mass_gev, label, is_valid_neutral = classify_resonance(selected_tracks)
    return ReconstructResponse(
        invariant_mass_gev=mass_gev,
        resonance_label=label,
        is_valid_neutral_pair=is_valid_neutral,
    )
