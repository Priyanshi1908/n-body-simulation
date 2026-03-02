export type FrameCallback = (dt: number, elapsed: number, frame: number) => void;

export class GameLoop {
  private _running = false;
  private _frame = 0;
  private _elapsed = 0;
  private _lastTime = 0;
  private _rafId = 0;
  private _targetFrameMs = 1000 / 60; // cap at 60fps — prevents thermal shutdown on 120Hz ProMotion

  // Rolling FPS over 60 frames
  private _frameTimes: number[] = [];
  private readonly _ftLen = 60;

  private _callback: FrameCallback;

  constructor(callback: FrameCallback) {
    this._callback = callback;
  }

  start() {
    if (this._running) return;
    this._running = true;
    this._lastTime = performance.now();
    this._tick();
  }

  stop() {
    this._running = false;
    cancelAnimationFrame(this._rafId);
  }

  get fps(): number {
    if (this._frameTimes.length < 2) return 0;
    const avg = this._frameTimes.reduce((a, b) => a + b, 0) / this._frameTimes.length;
    return avg > 0 ? 1000 / avg : 0;
  }

  get frame(): number { return this._frame; }
  get elapsed(): number { return this._elapsed; }

  private _tick = () => {
    if (!this._running) return;
    this._rafId = requestAnimationFrame(this._tick);

    const now = performance.now();
    const rawDt = now - this._lastTime;

    // Skip frame if we're ahead of target rate — halves GPU load on 120Hz ProMotion displays
    if (rawDt < this._targetFrameMs * 0.85) return;
    this._lastTime = now;

    // Clamp dt to prevent spiral-of-death on tab switch
    const dt = Math.min(rawDt, 50);

    // Rolling frame time
    this._frameTimes.push(rawDt);
    if (this._frameTimes.length > this._ftLen) this._frameTimes.shift();

    this._elapsed += dt;
    this._callback(dt / 1000, this._elapsed / 1000, this._frame++);
  };
}
