import type { HistogramBinV1, HistogramResponse } from '../types/event.ts';

const HIGGS_MIN_GEV = 120;
const HIGGS_MAX_GEV = 130;
const Z_MASS_GEV = 91.2;
const HIGGS_MASS_GEV = 125.1;

const MONO_FONT = '"JetBrains Mono", "SFMono-Regular", "Cascadia Code", Consolas, monospace';

interface PlotBounds {
  left: number;
  right: number;
  top: number;
  bottom: number;
  width: number;
  height: number;
}

export class HistogramCanvas {
  private readonly container: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly resizeObserver: ResizeObserver;

  private data: HistogramResponse | null = null;
  private activeMassGev: number | null = null;
  private reconstructedMassGev: number | null = null;
  private hoveredBinIndex: number | null = null;
  private cssWidth = 280;
  private cssHeight = 164;

  constructor(container: HTMLElement) {
    this.container = container;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'histogram-canvas';
    const context = this.canvas.getContext('2d');
    if (context === null) {
      throw new Error('Failed to acquire 2D rendering context for HistogramCanvas');
    }
    this.ctx = context;
    this.container.appendChild(this.canvas);

    this.canvas.addEventListener('pointermove', this.handlePointerMove);
    this.canvas.addEventListener('pointerleave', this.handlePointerLeave);

    this.resizeObserver = new ResizeObserver(this.handleResize);
    this.resizeObserver.observe(this.container);
    this.handleResize();
  }

  public setData(histogram: HistogramResponse | null): void {
    this.data = histogram;
    this.render();
  }

  public setActiveMass(massGev: number | null): void {
    this.activeMassGev = massGev;
    this.render();
  }

  public setReconstructedMass(massGev: number | null): void {
    this.reconstructedMassGev = massGev;
    this.render();
  }

  private getPlotBounds(): PlotBounds {
    const left = 28;
    const right = this.cssWidth - 10;
    const top = 22;
    const bottom = this.cssHeight - 22;
    return {
      left,
      right,
      top,
      bottom,
      width: Math.max(right - left, 1),
      height: Math.max(bottom - top, 1),
    };
  }

  private readonly handleResize = (): void => {
    const rect = this.container.getBoundingClientRect();
    const width = Math.max(Math.floor(rect.width), 160);
    const height = Math.max(Math.floor(rect.height), 132);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.cssWidth = width;
    this.cssHeight = height;
    this.canvas.width = Math.floor(width * dpr);
    this.canvas.height = Math.floor(height * dpr);
    this.canvas.style.width = `${width}px`;
    this.canvas.style.height = `${height}px`;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  };

  private readonly handlePointerMove = (event: PointerEvent): void => {
    if (this.data === null || this.data.bins.length === 0) {
      return;
    }
    const rect = this.canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const bounds = this.getPlotBounds();

    if (x < bounds.left || x > bounds.right || y < bounds.top || y > bounds.bottom) {
      if (this.hoveredBinIndex !== null) {
        this.hoveredBinIndex = null;
        this.render();
      }
      return;
    }

    const span = this.data.max_gev - this.data.min_gev;
    const hoveredMass = this.data.min_gev + ((x - bounds.left) / bounds.width) * span;
    const idx = this.data.bins.findIndex(
      (bin: HistogramBinV1) => hoveredMass >= bin.bin_start_gev && hoveredMass < bin.bin_end_gev,
    );
    const resolvedIdx =
      idx >= 0 ? idx : hoveredMass >= this.data.max_gev ? this.data.bins.length - 1 : null;

    if (resolvedIdx !== this.hoveredBinIndex) {
      this.hoveredBinIndex = resolvedIdx;
      this.render();
    }
  };

  private readonly handlePointerLeave = (): void => {
    if (this.hoveredBinIndex !== null) {
      this.hoveredBinIndex = null;
      this.render();
    }
  };

  private render(): void {
    const ctx = this.ctx;
    const w = this.cssWidth;
    const h = this.cssHeight;
    const bounds = this.getPlotBounds();

    ctx.clearRect(0, 0, w, h);

    // Subtle instrument plot frame background.
    ctx.fillStyle = 'rgba(4, 8, 14, 0.72)';
    ctx.fillRect(bounds.left, bounds.top, bounds.width, bounds.height);

    if (this.data === null || this.data.bins.length === 0) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.65)';
      ctx.font = `10px ${MONO_FONT}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('NO HISTOGRAM DATA', bounds.left + bounds.width / 2, bounds.top + bounds.height / 2);
      return;
    }

    const minGev = this.data.min_gev;
    const maxGev = this.data.max_gev;
    const spanGev = Math.max(maxGev - minGev, 1);

    const massToX = (gev: number): number =>
      bounds.left + ((gev - minGev) / spanGev) * bounds.width;

    const maxCount = Math.max(
      4,
      ...this.data.bins.map((bin: HistogramBinV1) => bin.count),
    );
    const niceMax = Math.ceil(maxCount / 2) * 2;
    const countToY = (count: number): number =>
      bounds.bottom - (count / niceMax) * bounds.height;

    // Shaded Higgs search window (120–130 GeV).
    const hWinLeft = Math.max(bounds.left, massToX(HIGGS_MIN_GEV));
    const hWinRight = Math.min(bounds.right, massToX(HIGGS_MAX_GEV));
    if (hWinRight > hWinLeft) {
      ctx.fillStyle = 'rgba(56, 189, 248, 0.13)';
      ctx.fillRect(hWinLeft, bounds.top, hWinRight - hWinLeft, bounds.height);
    }

    // Horizontal grid lines + Y-axis labels.
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.lineWidth = 1;
    ctx.font = `9px ${MONO_FONT}`;
    ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    const yTicks = 3;
    for (let i = 0; i <= yTicks; i += 1) {
      const val = Math.round((niceMax * i) / yTicks);
      const y = countToY(val);
      if (i > 0) {
        ctx.beginPath();
        ctx.moveTo(bounds.left, Math.round(y) + 0.5);
        ctx.lineTo(bounds.right, Math.round(y) + 0.5);
        ctx.stroke();
      }
      ctx.fillText(String(val), bounds.left - 5, y);
    }

    // Histogram bars + anomaly overlay bars.
    for (let i = 0; i < this.data.bins.length; i += 1) {
      const bin = this.data.bins[i];
      const x0 = massToX(bin.bin_start_gev);
      const x1 = massToX(bin.bin_end_gev);
      const barW = Math.max(1, x1 - x0 - 0.8);
      const isHovered = this.hoveredBinIndex === i;
      const inHiggsBand =
        bin.higgs_window_count > 0 ||
        (bin.bin_start_gev >= HIGGS_MIN_GEV && bin.bin_end_gev <= HIGGS_MAX_GEV);

      if (bin.count > 0) {
        const yTop = countToY(bin.count);
        const barH = Math.max(1, bounds.bottom - yTop);
        if (inHiggsBand) {
          ctx.fillStyle = isHovered ? 'rgba(56, 189, 248, 0.72)' : 'rgba(56, 189, 248, 0.42)';
        } else {
          ctx.fillStyle = isHovered ? 'rgba(148, 163, 184, 0.65)' : 'rgba(100, 140, 182, 0.34)';
        }
        ctx.fillRect(x0 + 0.4, yTop, barW, barH);
      }

      if (bin.anomaly_count > 0) {
        const ayTop = countToY(bin.anomaly_count);
        const aBarH = Math.max(1.5, bounds.bottom - ayTop);
        ctx.fillStyle = isHovered ? 'rgba(255, 51, 102, 0.95)' : 'rgba(255, 51, 102, 0.72)';
        ctx.fillRect(x0 + 0.4, ayTop, barW, aBarH);
      }

      if (isHovered) {
        ctx.strokeStyle = 'rgba(226, 232, 240, 0.75)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 + 0.4, bounds.top, barW, bounds.height);
      }
    }

    // Dashed reference markers for Z (91.2 GeV) and H (125.1 GeV).
    this.drawReferenceLine(massToX(Z_MASS_GEV), 'Z 91.2', 'rgba(148, 163, 184, 0.65)', bounds, 'right');
    this.drawReferenceLine(massToX(HIGGS_MASS_GEV), 'H 125.1', 'rgba(56, 189, 248, 0.9)', bounds, 'left');

    // Active event m4l_gev cursor.
    if (this.activeMassGev !== null && Number.isFinite(this.activeMassGev)) {
      this.drawMarkerCursor(
        this.activeMassGev,
        minGev,
        maxGev,
        massToX,
        bounds,
        '#00f5a0',
        12,
        false,
      );
    }

    // Custom reconstructed track-subset gold marker.
    if (this.reconstructedMassGev !== null && Number.isFinite(this.reconstructedMassGev)) {
      this.drawMarkerCursor(
        this.reconstructedMassGev,
        minGev,
        maxGev,
        massToX,
        bounds,
        '#ffd166',
        4,
        true,
      );
    }

    // Plot hairline border.
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
    ctx.lineWidth = 1;
    ctx.strokeRect(bounds.left + 0.5, bounds.top + 0.5, bounds.width - 1, bounds.height - 1);

    // X-axis GeV ticks.
    ctx.font = `9px ${MONO_FONT}`;
    ctx.fillStyle = 'rgba(148, 163, 184, 0.78)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let gev = Math.ceil(minGev / 50) * 50; gev <= maxGev; gev += 50) {
      const x = massToX(gev);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.beginPath();
      ctx.moveTo(x, bounds.bottom);
      ctx.lineTo(x, bounds.bottom + 3);
      ctx.stroke();
      ctx.fillText(String(gev), x, bounds.bottom + 5);
    }

    // Hover bin tooltip.
    if (this.hoveredBinIndex !== null) {
      const bin = this.data.bins[this.hoveredBinIndex];
      const text = `${bin.bin_start_gev.toFixed(1)}–${bin.bin_end_gev.toFixed(1)} GeV  n=${bin.count}` +
        (bin.anomaly_count > 0 ? `  anom=${bin.anomaly_count}` : '');
      ctx.font = `9px ${MONO_FONT}`;
      const textW = ctx.measureText(text).width;
      const boxW = textW + 10;
      const boxH = 16;
      const x = Math.min(bounds.right - boxW - 2, bounds.left + 4);
      const y = bounds.top + 4;
      ctx.fillStyle = 'rgba(6, 10, 16, 0.92)';
      ctx.fillRect(x, y, boxW, boxH);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.strokeRect(x + 0.5, y + 0.5, boxW - 1, boxH - 1);
      ctx.fillStyle = '#e2e8f0';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, x + 5, y + boxH / 2 + 0.5);
    }
  }

  private drawReferenceLine(
    x: number,
    label: string,
    color: string,
    bounds: PlotBounds,
    align: 'left' | 'right',
  ): void {
    if (x < bounds.left || x > bounds.right) {
      return;
    }
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, bounds.top);
    ctx.lineTo(x, bounds.bottom);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = `9px ${MONO_FONT}`;
    ctx.fillStyle = color;
    ctx.textBaseline = 'bottom';
    if (align === 'right') {
      ctx.textAlign = 'right';
      ctx.fillText(label, x - 3, bounds.top - 3);
    } else {
      ctx.textAlign = 'left';
      ctx.fillText(label, x + 3, bounds.top - 3);
    }
    ctx.restore();
  }

  private drawMarkerCursor(
    massGev: number,
    minGev: number,
    maxGev: number,
    massToX: (gev: number) => number,
    bounds: PlotBounds,
    color: string,
    markerOffsetY: number,
    drawTriangle: boolean,
  ): void {
    const ctx = this.ctx;
    const isBelow = massGev < minGev;
    const isAbove = massGev > maxGev;
    const x = Math.max(bounds.left + 1, Math.min(bounds.right - 1, massToX(massGev)));

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = drawTriangle ? 1.8 : 1.4;
    if (isBelow || isAbove) {
      ctx.setLineDash([2, 2]);
    }
    ctx.beginPath();
    ctx.moveTo(x, bounds.top);
    ctx.lineTo(x, bounds.bottom);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = color;
    const tipY = bounds.top + (drawTriangle ? 6 : markerOffsetY);
    if (drawTriangle) {
      ctx.beginPath();
      if (isBelow) {
        ctx.moveTo(x - 1, tipY - 2);
        ctx.lineTo(x + 5, tipY - 5);
        ctx.lineTo(x + 5, tipY + 1);
      } else if (isAbove) {
        ctx.moveTo(x + 1, tipY - 2);
        ctx.lineTo(x - 5, tipY - 5);
        ctx.lineTo(x - 5, tipY + 1);
      } else {
        ctx.moveTo(x, bounds.top + 6);
        ctx.lineTo(x - 4.5, bounds.top - 1);
        ctx.lineTo(x + 4.5, bounds.top - 1);
      }
      ctx.closePath();
      ctx.fill();
    } else {
      // Crisp active-event diamond indicator.
      ctx.beginPath();
      ctx.moveTo(x, bounds.top - 4);
      ctx.lineTo(x + 3.5, bounds.top);
      ctx.lineTo(x, bounds.top + 4);
      ctx.lineTo(x - 3.5, bounds.top);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  }

  public dispose(): void {
    this.resizeObserver.disconnect();
    this.canvas.removeEventListener('pointermove', this.handlePointerMove);
    this.canvas.removeEventListener('pointerleave', this.handlePointerLeave);
    if (this.canvas.parentElement === this.container) {
      this.container.removeChild(this.canvas);
    }
  }
}
