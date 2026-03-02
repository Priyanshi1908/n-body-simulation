/**
 * Live Roofline Model Visualization
 *
 * Shows the hardware performance envelope and where the current kernel sits:
 * - X axis: Arithmetic Intensity (FLOP/byte), log scale
 * - Y axis: Performance (GFLOP/s), log scale
 * - Bandwidth ceiling line (slope = bandwidth GB/s)
 * - Compute ceiling (horizontal line at peak GFLOP/s)
 * - Moving dot = current measured kernel operating point
 */

const CANVAS_ID = 'roofline-canvas';
const TOGGLE_ID = 'roofline-toggle';

export class RooflineDisplay {
  private canvas: HTMLCanvasElement;
  private ctx2d:  CanvasRenderingContext2D;
  private toggle: HTMLButtonElement;
  private visible = false;

  // Estimated hardware peaks (updated from calibration)
  private peakGflops = 3600;  // GFLOP/s (e.g., M2 GPU)
  private peakGBs    = 100;   // GB/s

  // Current measurement
  private measuredGflops = 0;
  private measuredAI     = 80; // theoretical AI for tiled O(N²)

  // History for smooth animation
  private dotHistory: Array<{ ai: number; gf: number }> = [];

  constructor() {
    this.canvas = document.getElementById(CANVAS_ID) as HTMLCanvasElement;
    this.ctx2d  = this.canvas.getContext('2d')!;
    this.toggle = document.getElementById(TOGGLE_ID) as HTMLButtonElement;

    // Physical canvas size
    this.canvas.width  = 300;
    this.canvas.height = 200;

    this.toggle.addEventListener('click', () => this._toggleVisible());
  }

  private _toggleVisible() {
    this.visible = !this.visible;
    this.canvas.classList.toggle('hidden', !this.visible);
    this.toggle.classList.toggle('active', this.visible);
  }

  /** Update with measured kernel performance. */
  update(params: {
    N: number;
    gpuMs: number;       // measured compute pass duration
    useYoshida: boolean;
    tileSize?: number;
  }) {
    const { N, gpuMs, tileSize = 64 } = params;
    if (gpuMs <= 0) return;

    // FLOPs: N² × 20 per frame (3 force evals if Yoshida, 1 if leapfrog)
    const forcePasses = params.useYoshida ? 3 : 1;
    const totalFlops  = N * N * 20 * forcePasses;
    const gpuSec      = gpuMs / 1000;
    this.measuredGflops = (totalFlops / gpuSec) / 1e9;

    // Arithmetic intensity of tiled kernel
    // AI = (N² × 20) / (N² × 16 / TILE) = 20 × TILE / 16
    this.measuredAI = (20 * tileSize) / 16;

    this.dotHistory.push({ ai: this.measuredAI, gf: this.measuredGflops });
    if (this.dotHistory.length > 60) this.dotHistory.shift();

    if (this.visible) this._draw();
  }

  /** Set hardware peaks (can be updated from calibration). */
  setPeaks(gflops: number, gbs: number) {
    this.peakGflops = gflops;
    this.peakGBs    = gbs;
  }

  private _draw() {
    const c   = this.ctx2d;
    const W   = this.canvas.width;
    const H   = this.canvas.height;
    const PAD = { l: 38, r: 12, t: 12, b: 28 };
    const IW  = W - PAD.l - PAD.r;
    const IH  = H - PAD.t - PAD.b;

    // Log scale ranges
    const AI_MIN = 0.5, AI_MAX = 1000;
    const GF_MIN = 0.1, GF_MAX = this.peakGflops * 3;

    const toX = (ai: number) => PAD.l + (Math.log10(ai / AI_MIN) / Math.log10(AI_MAX / AI_MIN)) * IW;
    const toY = (gf: number) => PAD.t + IH - (Math.log10(gf / GF_MIN) / Math.log10(GF_MAX / GF_MIN)) * IH;

    // ── Background ──
    c.clearRect(0, 0, W, H);
    c.fillStyle = 'rgba(6,6,18,0.0)';  // transparent (panel bg shows through)
    c.fillRect(0, 0, W, H);

    // ── Grid lines ──
    c.strokeStyle = 'rgba(80,120,255,0.12)';
    c.lineWidth = 1;
    for (const ai of [1, 10, 100]) {
      const x = toX(ai);
      c.beginPath(); c.moveTo(x, PAD.t); c.lineTo(x, PAD.t + IH); c.stroke();
    }
    for (const gf of [1, 10, 100, 1000]) {
      const y = toY(gf);
      if (y < PAD.t || y > PAD.t + IH) continue;
      c.beginPath(); c.moveTo(PAD.l, y); c.lineTo(PAD.l + IW, y); c.stroke();
    }

    // ── Bandwidth ceiling (slope line) ──
    // Performance = AI × bandwidth (below compute ceiling)
    c.strokeStyle = '#38d9f5';
    c.lineWidth   = 1.5;
    c.setLineDash([4, 3]);
    c.beginPath();
    let first = true;
    for (let ai = AI_MIN; ai <= AI_MAX; ai *= 1.1) {
      const gf = Math.min(ai * this.peakGBs, this.peakGflops);
      const x = toX(ai), y = toY(gf);
      if (y < PAD.t || y > PAD.t + IH) continue;
      if (first) { c.moveTo(x, y); first = false; }
      else c.lineTo(x, y);
    }
    c.stroke();
    c.setLineDash([]);

    // ── Compute ceiling ──
    const ceilY = toY(this.peakGflops);
    if (ceilY >= PAD.t) {
      c.strokeStyle = '#a78bfa';
      c.lineWidth   = 1.5;
      c.beginPath(); c.moveTo(PAD.l, ceilY); c.lineTo(PAD.l + IW, ceilY); c.stroke();
    }

    // ── Ridge point (intersection) ──
    const ridgeAI = this.peakGflops / this.peakGBs;
    const rx = toX(ridgeAI), ry = toY(this.peakGflops);
    if (rx >= PAD.l && ry >= PAD.t) {
      c.fillStyle = 'rgba(167,139,250,0.5)';
      c.beginPath(); c.arc(rx, ry, 3, 0, Math.PI * 2); c.fill();
    }

    // ── Labels ──
    c.fillStyle = 'rgba(80,120,255,0.6)';
    c.font      = '8px "SF Mono", monospace';
    c.textAlign = 'center';
    for (const ai of [1, 10, 100]) {
      c.fillText(`${ai}`, toX(ai), PAD.t + IH + 10);
    }
    c.textAlign = 'right';
    for (const gf of [1, 10, 100, 1000]) {
      const y = toY(gf);
      if (y < PAD.t || y > PAD.t + IH) continue;
      c.fillText(`${gf < 1000 ? gf : '1K'}`, PAD.l - 3, y + 3);
    }

    // Axis titles
    c.fillStyle = 'rgba(56,217,245,0.5)';
    c.font      = '7px "SF Mono", monospace';
    c.textAlign = 'center';
    c.fillText('Arithmetic Intensity (FLOP/byte)', PAD.l + IW / 2, H - 2);
    c.save();
    c.translate(9, PAD.t + IH / 2);
    c.rotate(-Math.PI / 2);
    c.fillText('GFLOP/s', 0, 0);
    c.restore();

    // ── Moving dot (current kernel) ──
    if (this.measuredGflops > 0) {
      const dx = toX(this.measuredAI);
      const dy = toY(this.measuredGflops);

      // Trail dots
      this.dotHistory.forEach((h, i) => {
        const alpha = i / this.dotHistory.length * 0.4;
        c.fillStyle = `rgba(246,216,96,${alpha})`;
        c.beginPath(); c.arc(toX(h.ai), toY(h.gf), 2, 0, Math.PI * 2); c.fill();
      });

      // Main dot
      c.fillStyle  = '#f6d860';
      c.shadowColor = '#f6d860';
      c.shadowBlur  = 8;
      c.beginPath(); c.arc(dx, dy, 5, 0, Math.PI * 2); c.fill();
      c.shadowBlur  = 0;

      // Label
      c.fillStyle = '#f6d860';
      c.font      = '8px "SF Mono", monospace';
      c.textAlign = 'left';
      c.fillText(`${this.measuredGflops.toFixed(0)} GFLOP/s`, dx + 7, dy + 3);
    }

    // ── Title ──
    c.fillStyle = 'rgba(56,217,245,0.8)';
    c.font      = '8px "SF Mono", monospace';
    c.textAlign = 'left';
    c.fillText('ROOFLINE', PAD.l, PAD.t - 2);
  }
}
