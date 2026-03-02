export interface MemorySnapshot {
  gpuMB:   number;   // estimated GPU texture + buffer memory
  jsMB:    number;   // JS heap in MB, or -1 if unavailable (non-Chrome)
  totalMB: number;   // gpuMB + jsMB (jsMB treated as 0 when unavailable)
}

/**
 * Monitors estimated memory usage and fires an alarm when thresholds are exceeded.
 *
 * GPU memory is analytically computed from known allocations (canvas dimensions + N).
 * We can't read actual VRAM/unified-memory usage from WebGPU, but because we track
 * every allocation ourselves, the estimate is exact.
 *
 * JS heap is read from performance.memory where available (Chrome/Edge only).
 * On Safari the js field will be -1 — only the GPU estimate is checked.
 */
export class MemoryGuard {
  /** GPU-only threshold (MB). Triggers stop even if JS heap is unknown. */
  readonly gpuThresholdMB: number;
  /** GPU + JS heap combined threshold (MB). */
  readonly totalThresholdMB: number;

  /** Called at most once when a threshold is first exceeded. */
  onExceed?: (snap: MemorySnapshot) => void;

  private _gpuBytes  = 0;
  private _triggered = false;

  constructor(gpuThresholdMB = 350, totalThresholdMB = 1200) {
    this.gpuThresholdMB   = gpuThresholdMB;
    this.totalThresholdMB = totalThresholdMB;
  }

  /** Update the tracked GPU allocation. Call after every resize and scene load. */
  setGpuBytes(bytes: number): void {
    this._gpuBytes = bytes;
  }

  get gpuMB(): number { return this._gpuBytes / (1024 * 1024); }

  /** JS heap in MB, or -1 when performance.memory is not exposed (Firefox, Safari). */
  get jsMB(): number {
    const mem = (performance as Performance & {
      memory?: { usedJSHeapSize: number };
    }).memory;
    return mem ? mem.usedJSHeapSize / (1024 * 1024) : -1;
  }

  get totalMB(): number {
    const js = this.jsMB;
    return this.gpuMB + (js >= 0 ? js : 0);
  }

  /**
   * Check current memory against thresholds.
   * If either threshold is exceeded, fires onExceed once and never again.
   * Returns the current snapshot regardless.
   */
  check(): MemorySnapshot {
    const snap: MemorySnapshot = {
      gpuMB:   this.gpuMB,
      jsMB:    this.jsMB,
      totalMB: this.totalMB,
    };

    if (!this._triggered) {
      const gpuOver   = snap.gpuMB > this.gpuThresholdMB;
      const totalOver = snap.jsMB >= 0 && snap.totalMB > this.totalThresholdMB;
      if (gpuOver || totalOver) {
        this._triggered = true;
        this.onExceed?.(snap);
      }
    }

    return snap;
  }

  /** Compact one-line summary for the HUD. */
  hudLine(snap: MemorySnapshot): string {
    if (snap.jsMB >= 0) {
      return `${snap.gpuMB.toFixed(0)}+${snap.jsMB.toFixed(0)} MB`;
    }
    return `~${snap.gpuMB.toFixed(0)} MB`;
  }

  /** True when the HUD value should be shown in warning colour. */
  isWarning(snap: MemorySnapshot): boolean {
    return snap.gpuMB > this.gpuThresholdMB * 0.7 ||
           (snap.jsMB >= 0 && snap.totalMB > this.totalThresholdMB * 0.7);
  }
}
