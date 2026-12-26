import {
  fetchEventById,
  fetchEvents,
  fetchHealth,
  fetchHistogram,
  reconstructTracks,
} from './api/client.ts';
import {
  DetectorScene,
  type CameraPreset,
  type DetectorLayerKey,
} from './scene/DetectorScene.ts';
import type {
  CollisionEventV1,
  EventChannel,
  EventSortField,
  EventSummaryV1,
  ReconstructResponse,
  SortOrder,
} from './types/event.ts';
import { HistogramCanvas } from './ui/HistogramCanvas.ts';
import './style.css';

type ChannelFilter = 'all' | EventChannel;
type SortOptionKey = 'event_id_asc' | 'm4l_desc' | 'anomaly_desc';
type PlaybackSpeed = 0.25 | 0.5 | 1;

interface SortConfig {
  sort_by: EventSortField;
  order: SortOrder;
}

const SORT_OPTIONS: Record<SortOptionKey, SortConfig> = {
  event_id_asc: { sort_by: 'event_id', order: 'asc' },
  m4l_desc: { sort_by: 'm4l_gev', order: 'desc' },
  anomaly_desc: { sort_by: 'anomaly_score', order: 'desc' },
};

const REPLAY_BASE_DURATION_SEC = 2.4;

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function getErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return error.message;
  }
  return String(error);
}

function requireElement<T extends HTMLElement>(parent: ParentNode, selector: string): T {
  const el = parent.querySelector<T>(selector);
  if (el === null) {
    throw new Error(`Missing required UI element: ${selector}`);
  }
  return el;
}

function channelClass(channel: EventChannel): string {
  if (channel === '4e') {
    return 'ch-4e';
  }
  if (channel === '4mu') {
    return 'ch-4mu';
  }
  return 'ch-2e2mu';
}

function formatCharge(charge: -1 | 1): string {
  return charge > 0 ? '+' : '−';
}

function formatSigned(value: number, digits = 2): string {
  return value >= 0 ? `+${value.toFixed(digits)}` : value.toFixed(digits);
}

function shortEventId(eventId: string): string {
  return eventId.startsWith('atlas-') ? eventId.slice(6) : eventId;
}

function classifyBadgeStyle(label: string, isValidNeutral: boolean): string {
  const lower = label.toLowerCase();
  if (lower.includes('higgs')) {
    return 'higgs';
  }
  if (lower.includes('z')) {
    return 'z-boson';
  }
  if (!isValidNeutral) {
    return 'invalid';
  }
  return '';
}

function buildConsoleMarkup(): string {
  return `
    <div class="console-shell">
      <div id="viewport-container" class="viewport-layer" aria-label="3D LHC detector viewport"></div>

      <header class="top-bar">
        <div class="top-group">
          <div class="brand-mark">
            <span class="brand-ring" aria-hidden="true"></span>
            <span class="brand-title">ATLAS // 4ℓ MONITOR</span>
          </div>
          <div class="telemetry-chip" id="health-chip" title="Backend dataset status">
            <span class="status-dot" id="health-dot"></span>
            <span id="health-text">CONNECTING…</span>
          </div>
          <div class="telemetry-chip">
            <span class="telemetry-hide-sm">EVT</span>
            <strong id="active-event-id">—</strong>
            <span id="active-channel-pill" class="channel-pill">—</span>
          </div>
          <div class="alert-pill higgs" id="pill-higgs">HIGGS WINDOW</div>
          <div class="alert-pill anomaly" id="pill-anomaly">ANOMALY</div>
        </div>

        <div class="top-group">
          <div class="seg-group" role="group" aria-label="Camera presets">
            <button type="button" class="seg-btn active" data-camera="perspective">3D</button>
            <button type="button" class="seg-btn" data-camera="endcap">X-Y End-Cap</button>
            <button type="button" class="seg-btn" data-camera="side">Z-Y Side</button>
          </div>
          <div class="top-group" role="group" aria-label="Detector layers">
            <button type="button" class="layer-btn active" data-layer="beamPipe">Beam</button>
            <button type="button" class="layer-btn active" data-layer="tracker">Tracker</button>
            <button type="button" class="layer-btn active" data-layer="calorimeter">Calo</button>
            <button type="button" class="layer-btn active" data-layer="muon">Muon</button>
          </div>
        </div>
      </header>

      <div id="status-banner" class="status-banner hidden" role="alert"></div>

      <aside class="left-dock glass-panel" aria-label="Collision event browser">
        <div class="panel-header">
          <span class="panel-title">Event Browser</span>
          <span class="panel-count" id="event-list-count">0 / 0</span>
        </div>

        <div class="filter-section">
          <div class="filter-row">
            <div class="seg-group" role="group" aria-label="Channel filter">
              <button type="button" class="seg-btn active" data-channel="all">All</button>
              <button type="button" class="seg-btn" data-channel="4e">4e</button>
              <button type="button" class="seg-btn" data-channel="4mu">4μ</button>
              <button type="button" class="seg-btn" data-channel="2e2mu">2e2μ</button>
            </div>
          </div>

          <div class="filter-row">
            <button type="button" class="toggle-chip higgs" id="toggle-higgs-only">Higgs Window Only</button>
            <button type="button" class="toggle-chip anomaly" id="toggle-anomalies-only">Anomalies Only</button>
          </div>

          <div class="filter-row">
            <label for="sort-select" class="sort-label">SORT</label>
            <select id="sort-select" class="sort-select">
              <option value="event_id_asc">Event ID</option>
              <option value="m4l_desc">M_4l Desc</option>
              <option value="anomaly_desc">Anomaly Score Desc</option>
            </select>
          </div>
        </div>

        <div class="event-list" id="event-list" role="listbox" aria-label="Filtered collision events">
          <div class="empty-state">Loading events…</div>
        </div>
      </aside>

      <aside class="right-dock glass-panel" aria-label="Kinematics and invariant-mass reconstruction">
        <section class="dock-section">
          <div class="panel-header">
            <span class="panel-title">Event Telemetry</span>
            <span class="panel-count" id="event-release-badge">—</span>
          </div>
          <div class="metrics-grid">
            <div class="metric-cell">
              <div class="metric-label">M_4ℓ</div>
              <div class="metric-value" id="metric-m4l">—</div>
            </div>
            <div class="metric-cell">
              <div class="metric-label">Z₁ / Z₂ (GeV)</div>
              <div class="metric-value" id="metric-pairs">—</div>
            </div>
            <div class="metric-cell">
              <div class="metric-label">Anomaly</div>
              <div class="metric-value" id="metric-score">—</div>
            </div>
          </div>
        </section>

        <section class="dock-section">
          <div class="panel-header">
            <span class="panel-title">Lepton Tracks (B = 2.0 T)</span>
            <span class="panel-count" id="selected-count-label">0 selected</span>
          </div>
          <div class="track-table-wrap">
            <table class="track-table" aria-label="Event lepton tracks">
              <thead>
                <tr>
                  <th>ID / Type</th>
                  <th>pT</th>
                  <th>η</th>
                  <th>φ</th>
                  <th>E</th>
                </tr>
              </thead>
              <tbody id="track-table-body">
                <tr><td colspan="5" class="empty-state">No event loaded</td></tr>
              </tbody>
            </table>
          </div>
          <div class="track-actions">
            <span class="track-actions-note">Click 3D track or row</span>
            <div class="track-actions-btns">
              <button type="button" class="mini-btn" id="btn-select-all">Select All 4</button>
              <button type="button" class="mini-btn" id="btn-clear-sel">Clear</button>
            </div>
          </div>

          <div class="recon-box" id="recon-box">
            <div class="recon-top">
              <span class="recon-label-title">Reconstructed M_inv</span>
              <span class="recon-mass" id="recon-mass">—<span class="recon-unit">GeV</span></span>
            </div>
            <div class="recon-meta">
              <span class="resonance-badge" id="recon-badge">Select 2–4 tracks</span>
              <span class="neutral-flag" id="recon-neutral"></span>
            </div>
          </div>
        </section>

        <section class="dock-section">
          <div class="panel-header">
            <span class="panel-title">M_4ℓ Spectrum (50–300 GeV)</span>
            <span class="panel-count" id="hist-meta">—</span>
          </div>
          <div class="histogram-wrap">
            <div class="histogram-stage" id="histogram-container"></div>
            <div class="histogram-legend">
              <span class="legend-item"><span class="legend-swatch" style="background: rgba(100,140,182,0.5);"></span>All</span>
              <span class="legend-item"><span class="legend-swatch" style="background: rgba(56,189,248,0.6);"></span>H 120–130</span>
              <span class="legend-item"><span class="legend-swatch" style="background: rgba(255,51,102,0.8);"></span>Anomaly</span>
              <span class="legend-item"><span class="legend-line" style="background: #00f5a0;"></span>Event</span>
              <span class="legend-item"><span class="legend-line" style="background: #ffd166;"></span>Recon</span>
            </div>
          </div>
        </section>
      </aside>

      <div class="viewport-hint" aria-hidden="true">
        <span><span class="viewport-legend-dot" style="background: #00f5a0;"></span>e± (Calo r=5.0)</span>
        <span><span class="viewport-legend-dot" style="background: #ff3366;"></span>μ± (Muon r=8.5)</span>
        <span><span class="viewport-legend-dot" style="background: #ffd166;"></span>Selected</span>
      </div>

      <footer class="playback-bar glass-panel" aria-label="Collision replay controls">
        <button type="button" class="play-btn" id="btn-play-pause" aria-label="Play or pause replay" title="Play / Pause (Space)"></button>
        <div class="seg-group" role="group" aria-label="Replay speed">
          <button type="button" class="seg-btn" data-speed="0.25">0.25×</button>
          <button type="button" class="seg-btn" data-speed="0.5">0.5×</button>
          <button type="button" class="seg-btn active" data-speed="1">1×</button>
        </div>
        <div class="scrubber-wrap">
          <input
            id="time-scrubber"
            class="scrubber-input"
            type="range"
            min="0"
            max="1000"
            step="1"
            value="1000"
            aria-label="Collision replay progress"
          />
        </div>
        <div class="time-readout" id="time-readout">100% <span>· 35.0 ns</span></div>
      </footer>
    </div>
  `;
}

const PLAY_ICON =
  '<svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true"><path d="M2.5 1.5l8 4.5-8 4.5V1.5z"/></svg>';
const PAUSE_ICON =
  '<svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true"><rect x="2" y="1.5" width="3" height="9"/><rect x="7" y="1.5" width="3" height="9"/></svg>';

function main(): void {
  const root = requireElement<HTMLDivElement>(document, '#app');
  root.innerHTML = buildConsoleMarkup();

  // DOM references
  const viewportContainer = requireElement<HTMLDivElement>(root, '#viewport-container');
  const histogramContainer = requireElement<HTMLDivElement>(root, '#histogram-container');
  const statusBanner = requireElement<HTMLDivElement>(root, '#status-banner');
  const healthDot = requireElement<HTMLSpanElement>(root, '#health-dot');
  const healthText = requireElement<HTMLSpanElement>(root, '#health-text');
  const activeEventIdEl = requireElement<HTMLElement>(root, '#active-event-id');
  const activeChannelPill = requireElement<HTMLSpanElement>(root, '#active-channel-pill');
  const pillHiggs = requireElement<HTMLDivElement>(root, '#pill-higgs');
  const pillAnomaly = requireElement<HTMLDivElement>(root, '#pill-anomaly');

  const eventListCountEl = requireElement<HTMLSpanElement>(root, '#event-list-count');
  const eventListEl = requireElement<HTMLDivElement>(root, '#event-list');
  const toggleHiggsBtn = requireElement<HTMLButtonElement>(root, '#toggle-higgs-only');
  const toggleAnomaliesBtn = requireElement<HTMLButtonElement>(root, '#toggle-anomalies-only');
  const sortSelect = requireElement<HTMLSelectElement>(root, '#sort-select');

  const eventReleaseBadge = requireElement<HTMLSpanElement>(root, '#event-release-badge');
  const metricM4l = requireElement<HTMLDivElement>(root, '#metric-m4l');
  const metricPairs = requireElement<HTMLDivElement>(root, '#metric-pairs');
  const metricScore = requireElement<HTMLDivElement>(root, '#metric-score');
  const selectedCountLabel = requireElement<HTMLSpanElement>(root, '#selected-count-label');
  const trackTableBody = requireElement<HTMLTableSectionElement>(root, '#track-table-body');
  const btnSelectAll = requireElement<HTMLButtonElement>(root, '#btn-select-all');
  const btnClearSel = requireElement<HTMLButtonElement>(root, '#btn-clear-sel');

  const reconBox = requireElement<HTMLDivElement>(root, '#recon-box');
  const reconMass = requireElement<HTMLSpanElement>(root, '#recon-mass');
  const reconBadge = requireElement<HTMLSpanElement>(root, '#recon-badge');
  const reconNeutral = requireElement<HTMLSpanElement>(root, '#recon-neutral');
  const histMeta = requireElement<HTMLSpanElement>(root, '#hist-meta');

  const btnPlayPause = requireElement<HTMLButtonElement>(root, '#btn-play-pause');
  const scrubber = requireElement<HTMLInputElement>(root, '#time-scrubber');
  const timeReadout = requireElement<HTMLDivElement>(root, '#time-readout');

  // Application state
  let events: EventSummaryV1[] = [];
  let totalEvents = 0;
  let activeEvent: CollisionEventV1 | null = null;
  let selectedTrackIds: number[] = [];
  let hoveredTrackId: number | null = null;

  let channelFilter: ChannelFilter = 'all';
  let higgsOnly = false;
  let anomaliesOnly = false;
  let sortKey: SortOptionKey = 'event_id_asc';

  let progress = 1;
  let isPlaying = false;
  let playbackSpeed: PlaybackSpeed = 1;
  let lastFrameMs: number | null = null;
  let playbackRafId: number | null = null;

  let listAbort: AbortController | null = null;
  let detailAbort: AbortController | null = null;
  let reconAbort: AbortController | null = null;
  let statusTimeoutId: number | null = null;

  const histogram = new HistogramCanvas(histogramContainer);

  const detectorScene = new DetectorScene(viewportContainer, {
    onSelectionChange: (ids: number[]) => {
      selectedTrackIds = ids;
      syncTrackSelectionUI();
      void runReconstruction();
    },
    onTrackHover: (trackId: number | null) => {
      hoveredTrackId = trackId;
      syncTrackHoverUI();
    },
  });

  function showStatusError(message: string): void {
    statusBanner.textContent = message;
    statusBanner.classList.remove('hidden');
    if (statusTimeoutId !== null) {
      window.clearTimeout(statusTimeoutId);
    }
    statusTimeoutId = window.setTimeout(() => {
      statusBanner.classList.add('hidden');
      statusTimeoutId = null;
    }, 6000);
  }

  function clearStatusError(): void {
    statusBanner.classList.add('hidden');
  }

  function updateProgressUI(t: number): void {
    progress = Math.max(0, Math.min(1, t));
    scrubber.value = String(Math.round(progress * 1000));
    const pct = Math.round(progress * 100);
    const ns = (progress * 35.0).toFixed(1);
    timeReadout.innerHTML = `${pct}% <span>· ${ns} ns</span>`;
    detectorScene.setProgress(progress);
  }

  function updatePlayButton(): void {
    btnPlayPause.innerHTML = isPlaying ? PAUSE_ICON : PLAY_ICON;
    btnPlayPause.setAttribute('aria-pressed', String(isPlaying));
  }

  function stopPlayback(): void {
    isPlaying = false;
    lastFrameMs = null;
    if (playbackRafId !== null) {
      window.cancelAnimationFrame(playbackRafId);
      playbackRafId = null;
    }
    updatePlayButton();
  }

  function startPlayback(): void {
    if (progress >= 0.999) {
      updateProgressUI(0);
    }
    if (isPlaying) {
      return;
    }
    isPlaying = true;
    lastFrameMs = null;
    updatePlayButton();

    const step = (nowMs: number): void => {
      if (!isPlaying) {
        return;
      }
      if (lastFrameMs !== null) {
        const dtSec = Math.min((nowMs - lastFrameMs) / 1000, 0.05);
        const nextProgress = progress + (dtSec * playbackSpeed) / REPLAY_BASE_DURATION_SEC;
        if (nextProgress >= 1) {
          updateProgressUI(1);
          stopPlayback();
          return;
        }
        updateProgressUI(nextProgress);
      }
      lastFrameMs = nowMs;
      playbackRafId = window.requestAnimationFrame(step);
    };

    playbackRafId = window.requestAnimationFrame(step);
  }

  function renderReconstructionState(result: ReconstructResponse | null, message?: string): void {
    if (result === null) {
      reconBox.classList.remove('active');
      reconMass.innerHTML = `—<span class="recon-unit">GeV</span>`;
      reconBadge.className = 'resonance-badge';
      reconBadge.textContent = message ?? 'Select 2–4 tracks';
      reconNeutral.className = 'neutral-flag';
      reconNeutral.textContent = '';
      histogram.setReconstructedMass(null);
      return;
    }

    reconBox.classList.add('active');
    reconMass.innerHTML = `${result.invariant_mass_gev.toFixed(2)}<span class="recon-unit">GeV</span>`;
    const badgeVariant = classifyBadgeStyle(result.resonance_label, result.is_valid_neutral_pair);
    reconBadge.className = badgeVariant ? `resonance-badge ${badgeVariant}` : 'resonance-badge';
    reconBadge.textContent = result.resonance_label;
    reconNeutral.className = result.is_valid_neutral_pair
      ? 'neutral-flag valid'
      : 'neutral-flag invalid';
    reconNeutral.textContent = result.is_valid_neutral_pair ? 'ΣQ = 0 ✓' : 'Non-neutral';
    histogram.setReconstructedMass(result.invariant_mass_gev);
  }

  async function runReconstruction(): Promise<void> {
    if (reconAbort !== null) {
      reconAbort.abort();
      reconAbort = null;
    }

    if (activeEvent === null || selectedTrackIds.length < 2) {
      renderReconstructionState(
        null,
        selectedTrackIds.length === 1 ? 'Select 1–3 more tracks' : 'Select 2–4 tracks',
      );
      return;
    }

    const controller = new AbortController();
    reconAbort = controller;
    reconBadge.textContent = 'Computing…';

    try {
      const response = await reconstructTracks(
        {
          event_id: activeEvent.event_id,
          track_ids: selectedTrackIds,
        },
        controller.signal,
      );
      if (controller.signal.aborted) {
        return;
      }
      renderReconstructionState(response);
    } catch (error: unknown) {
      if (isAbortError(error)) {
        return;
      }
      renderReconstructionState(null, 'Reconstruct failed');
      showStatusError(`Reconstruction failed: ${getErrorMessage(error)}`);
    } finally {
      if (reconAbort === controller) {
        reconAbort = null;
      }
    }
  }

  function syncTrackHoverUI(): void {
    const rows = trackTableBody.querySelectorAll<HTMLTableRowElement>('tr[data-track-id]');
    for (const row of rows) {
      const id = Number(row.dataset.trackId);
      row.classList.toggle('hovered', hoveredTrackId !== null && id === hoveredTrackId);
    }
  }

  function syncTrackSelectionUI(): void {
    const selectedSet = new Set(selectedTrackIds);
    selectedCountLabel.textContent = `${selectedTrackIds.length} selected`;

    const rows = trackTableBody.querySelectorAll<HTMLTableRowElement>('tr[data-track-id]');
    for (const row of rows) {
      const id = Number(row.dataset.trackId);
      row.classList.toggle('selected', selectedSet.has(id));
    }
  }

  function renderTrackTable(event: CollisionEventV1): void {
    trackTableBody.innerHTML = '';
    for (const track of event.tracks) {
      const row = document.createElement('tr');
      row.className = 'track-row';
      row.dataset.trackId = String(track.track_id);

      const typeLabel = track.pdg_id === 11 ? 'e' : 'μ';
      const swatchClass = track.pdg_id === 11 ? 'electron' : 'muon';

      row.innerHTML = `
        <td><span class="track-swatch ${swatchClass}"></span>#${track.track_id} ${typeLabel}${formatCharge(track.charge)}</td>
        <td>${track.pt_gev.toFixed(1)}</td>
        <td>${formatSigned(track.eta, 2)}</td>
        <td>${formatSigned(track.phi, 2)}</td>
        <td>${track.energy_gev.toFixed(1)}</td>
      `;

      row.addEventListener('click', () => {
        const idx = selectedTrackIds.indexOf(track.track_id);
        if (idx >= 0) {
          selectedTrackIds = selectedTrackIds.filter((id) => id !== track.track_id);
        } else {
          selectedTrackIds = [...selectedTrackIds, track.track_id].sort((a, b) => a - b);
        }
        detectorScene.setSelectedTrackIds(selectedTrackIds);
        syncTrackSelectionUI();
        void runReconstruction();
      });

      trackTableBody.appendChild(row);
    }
    syncTrackSelectionUI();
    syncTrackHoverUI();
  }

  function renderActiveEventHeader(event: CollisionEventV1): void {
    activeEventIdEl.textContent = shortEventId(event.event_id);
    activeEventIdEl.title = event.event_id;

    activeChannelPill.textContent = event.channel === '4mu' ? '4μ' : event.channel === '2e2mu' ? '2e2μ' : '4e';
    activeChannelPill.className = `channel-pill ${channelClass(event.channel)}`;

    pillHiggs.classList.toggle('active', event.is_higgs_window);
    pillAnomaly.classList.toggle('active', event.is_anomaly);

    eventReleaseBadge.textContent = event.dataset_release;

    metricM4l.textContent = `${event.m4l_gev.toFixed(2)} GeV`;
    metricM4l.className = event.is_higgs_window ? 'metric-value higgs' : 'metric-value';

    metricPairs.textContent = `${event.pair_masses_gev[0].toFixed(1)} / ${event.pair_masses_gev[1].toFixed(1)}`;

    metricScore.textContent = formatSigned(event.anomaly_score, 3);
    metricScore.className = event.is_anomaly ? 'metric-value anomaly' : 'metric-value';
  }

  function renderEventList(): void {
    eventListCountEl.textContent = `${events.length} / ${totalEvents}`;
    eventListEl.innerHTML = '';

    if (events.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent = 'No events match active filters';
      eventListEl.appendChild(empty);
      return;
    }

    const fragment = document.createDocumentFragment();
    for (const item of events) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'event-row';
      btn.setAttribute('role', 'option');
      const isActive = activeEvent !== null && activeEvent.event_id === item.event_id;
      btn.classList.toggle('active', isActive);
      btn.setAttribute('aria-selected', String(isActive));
      btn.dataset.eventId = item.event_id;
      btn.title = item.event_id;

      const chDisplay = item.channel === '4mu' ? '4μ' : item.channel === '2e2mu' ? '2e2μ' : '4e';
      const higgsDot = item.is_higgs_window
        ? '<span class="flag-dot higgs" title="Higgs window (120–130 GeV)"></span>'
        : '';
      const anomDot = item.is_anomaly
        ? '<span class="flag-dot anomaly" title="Anomaly event"></span>'
        : '';

      btn.innerHTML = `
        <span class="event-row-id">${shortEventId(item.event_id)}</span>
        <span class="event-row-mass ${item.is_higgs_window ? 'in-higgs' : ''}">${item.m4l_gev.toFixed(1)} GeV</span>
        <span class="event-row-meta">
          <span class="channel-pill ${channelClass(item.channel)}">${chDisplay}</span>
          ${higgsDot}${anomDot}
        </span>
        <span class="event-row-score">s ${formatSigned(item.anomaly_score, 3)}</span>
      `;

      btn.addEventListener('click', () => {
        void selectEvent(item.event_id);
      });

      fragment.appendChild(btn);
    }
    eventListEl.appendChild(fragment);
  }

  function highlightActiveRow(): void {
    const rows = eventListEl.querySelectorAll<HTMLButtonElement>('button[data-event-id]');
    for (const row of rows) {
      const isActive = activeEvent !== null && row.dataset.eventId === activeEvent.event_id;
      row.classList.toggle('active', isActive);
      row.setAttribute('aria-selected', String(isActive));
    }
  }

  async function selectEvent(eventId: string): Promise<void> {
    if (detailAbort !== null) {
      detailAbort.abort();
      detailAbort = null;
    }
    if (reconAbort !== null) {
      reconAbort.abort();
      reconAbort = null;
    }

    const controller = new AbortController();
    detailAbort = controller;

    try {
      const detail = await fetchEventById(eventId, controller.signal);
      if (controller.signal.aborted) {
        return;
      }

      clearStatusError();
      activeEvent = detail;
      selectedTrackIds = [];
      hoveredTrackId = null;

      detectorScene.loadEvent(detail);
      renderActiveEventHeader(detail);
      renderTrackTable(detail);
      renderReconstructionState(null, 'Select 2–4 tracks');
      histogram.setActiveMass(detail.m4l_gev);
      highlightActiveRow();

      // Play smooth collision expansion on load.
      stopPlayback();
      updateProgressUI(0);
      startPlayback();
    } catch (error: unknown) {
      if (isAbortError(error)) {
        return;
      }
      showStatusError(`Failed to load event ${eventId}: ${getErrorMessage(error)}`);
    } finally {
      if (detailAbort === controller) {
        detailAbort = null;
      }
    }
  }

  async function loadEventList(selectInitialHiggs: boolean): Promise<void> {
    if (listAbort !== null) {
      listAbort.abort();
      listAbort = null;
    }
    const controller = new AbortController();
    listAbort = controller;
    const sortCfg = SORT_OPTIONS[sortKey];

    try {
      const response = await fetchEvents(
        {
          channel: channelFilter === 'all' ? undefined : channelFilter,
          higgs_only: higgsOnly,
          anomalies_only: anomaliesOnly,
          sort_by: sortCfg.sort_by,
          order: sortCfg.order,
          limit: 500,
          offset: 0,
        },
        controller.signal,
      );
      if (controller.signal.aborted) {
        return;
      }

      events = response.items;
      totalEvents = response.total;
      renderEventList();

      if (selectInitialHiggs && events.length > 0) {
        const firstHiggs = events.find((item) => item.is_higgs_window);
        const target = firstHiggs ?? events[0];
        await selectEvent(target.event_id);
        // Scroll the active row into view nicely.
        const activeBtn = eventListEl.querySelector<HTMLButtonElement>(
          `button[data-event-id="${CSS.escape(target.event_id)}"]`,
        );
        activeBtn?.scrollIntoView({ block: 'nearest' });
      }
    } catch (error: unknown) {
      if (isAbortError(error)) {
        return;
      }
      eventListEl.innerHTML = '<div class="empty-state">Failed to fetch events</div>';
      showStatusError(`Event query failed: ${getErrorMessage(error)}`);
    } finally {
      if (listAbort === controller) {
        listAbort = null;
      }
    }
  }

  // Wire top-bar camera presets
  const cameraButtons = root.querySelectorAll<HTMLButtonElement>('button[data-camera]');
  for (const btn of cameraButtons) {
    btn.addEventListener('click', () => {
      const preset = btn.dataset.camera as CameraPreset | undefined;
      if (preset === undefined) {
        return;
      }
      for (const other of cameraButtons) {
        other.classList.toggle('active', other === btn);
      }
      detectorScene.setCameraPreset(preset);
    });
  }

  // Wire detector layer toggles
  const layerButtons = root.querySelectorAll<HTMLButtonElement>('button[data-layer]');
  for (const btn of layerButtons) {
    btn.addEventListener('click', () => {
      const key = btn.dataset.layer as DetectorLayerKey | undefined;
      if (key === undefined) {
        return;
      }
      const nextActive = !btn.classList.contains('active');
      btn.classList.toggle('active', nextActive);
      detectorScene.setLayerVisibility(key, nextActive);
    });
  }

  // Wire channel filter pills
  const channelButtons = root.querySelectorAll<HTMLButtonElement>('button[data-channel]');
  for (const btn of channelButtons) {
    btn.addEventListener('click', () => {
      const raw = btn.dataset.channel as ChannelFilter | undefined;
      if (raw === undefined) {
        return;
      }
      channelFilter = raw;
      for (const other of channelButtons) {
        other.classList.toggle('active', other === btn);
      }
      void loadEventList(false);
    });
  }

  // Wire Higgs / anomaly toggle pills
  toggleHiggsBtn.addEventListener('click', () => {
    higgsOnly = !higgsOnly;
    toggleHiggsBtn.classList.toggle('active', higgsOnly);
    void loadEventList(false);
  });

  toggleAnomaliesBtn.addEventListener('click', () => {
    anomaliesOnly = !anomaliesOnly;
    toggleAnomaliesBtn.classList.toggle('active', anomaliesOnly);
    void loadEventList(false);
  });

  // Wire sort selector
  sortSelect.addEventListener('change', () => {
    const val = sortSelect.value as SortOptionKey;
    if (val in SORT_OPTIONS) {
      sortKey = val;
      void loadEventList(false);
    }
  });

  // Wire Select All 4 / Clear buttons
  btnSelectAll.addEventListener('click', () => {
    if (activeEvent === null) {
      return;
    }
    selectedTrackIds = activeEvent.tracks.map((track) => track.track_id).sort((a, b) => a - b);
    detectorScene.setSelectedTrackIds(selectedTrackIds);
    syncTrackSelectionUI();
    void runReconstruction();
  });

  btnClearSel.addEventListener('click', () => {
    selectedTrackIds = [];
    detectorScene.setSelectedTrackIds(selectedTrackIds);
    syncTrackSelectionUI();
    void runReconstruction();
  });

  // Wire playback controls
  updatePlayButton();
  btnPlayPause.addEventListener('click', () => {
    if (isPlaying) {
      stopPlayback();
    } else {
      startPlayback();
    }
  });

  const speedButtons = root.querySelectorAll<HTMLButtonElement>('button[data-speed]');
  for (const btn of speedButtons) {
    btn.addEventListener('click', () => {
      const parsed = Number(btn.dataset.speed);
      if (parsed === 0.25 || parsed === 0.5 || parsed === 1) {
        playbackSpeed = parsed;
        for (const other of speedButtons) {
          other.classList.toggle('active', other === btn);
        }
      }
    });
  }

  scrubber.addEventListener('input', () => {
    stopPlayback();
    updateProgressUI(Number(scrubber.value) / 1000);
  });

  // Keyboard shortcuts for scientific console ergonomics.
  window.addEventListener('keydown', (event: KeyboardEvent) => {
    const target = event.target;
    if (
      target instanceof HTMLInputElement ||
      target instanceof HTMLSelectElement ||
      target instanceof HTMLTextAreaElement
    ) {
      return;
    }

    if (event.code === 'Space') {
      event.preventDefault();
      if (isPlaying) {
        stopPlayback();
      } else {
        startPlayback();
      }
    } else if (event.key === '1') {
      detectorScene.setCameraPreset('perspective');
      for (const b of cameraButtons) {
        b.classList.toggle('active', b.dataset.camera === 'perspective');
      }
    } else if (event.key === '2') {
      detectorScene.setCameraPreset('endcap');
      for (const b of cameraButtons) {
        b.classList.toggle('active', b.dataset.camera === 'endcap');
      }
    } else if (event.key === '3') {
      detectorScene.setCameraPreset('side');
      for (const b of cameraButtons) {
        b.classList.toggle('active', b.dataset.camera === 'side');
      }
    } else if (event.key === 'r' || event.key === 'R') {
      stopPlayback();
      updateProgressUI(0);
      startPlayback();
    }
  });

  // Clean up on page unload.
  window.addEventListener('beforeunload', () => {
    stopPlayback();
    listAbort?.abort();
    detailAbort?.abort();
    reconAbort?.abort();
    histogram.dispose();
    detectorScene.dispose();
  });

  // Boot sequence: load health, histogram, and event list in parallel.
  async function bootstrap(): Promise<void> {
    const healthPromise = fetchHealth()
      .then((health) => {
        healthDot.className = 'status-dot online';
        healthText.textContent = `${health.dataset_release} · ${health.event_count} EVTS`;
      })
      .catch((error: unknown) => {
        healthDot.className = 'status-dot error';
        healthText.textContent = 'API OFFLINE';
        showStatusError(`Health check failed: ${getErrorMessage(error)}`);
      });

    const histPromise = fetchHistogram({ bin_width_gev: 2.5, min_gev: 50, max_gev: 300 })
      .then((hist) => {
        histogram.setData(hist);
        histMeta.textContent = `${hist.total_events} EVTS · ${hist.higgs_window_total} H`;
      })
      .catch((error: unknown) => {
        histMeta.textContent = 'ERROR';
        showStatusError(`Histogram fetch failed: ${getErrorMessage(error)}`);
      });

    const listPromise = loadEventList(true);

    await Promise.allSettled([healthPromise, histPromise, listPromise]);
  }

  void bootstrap();
}

main();
