/** Tracks kinetic energy and virial ratio from CPU-side readback. */
export class EnergyMonitor {
  private _history: number[] = [];  // KE history
  private _baseKE  = 0;
  private _samples = 0;

  /** Compute KE from a snapshot of the particle arrays (CPU side, every N frames). */
  computeKE(positions: Float32Array, velocities: Float32Array, N: number): number {
    let ke = 0;
    for (let i = 0; i < N; i++) {
      const mass = positions[i * 4 + 3];
      const vx   = velocities[i * 4 + 0];
      const vy   = velocities[i * 4 + 1];
      const vz   = velocities[i * 4 + 2];
      ke += 0.5 * mass * (vx * vx + vy * vy + vz * vz);
    }
    return ke;
  }

  record(ke: number) {
    if (this._samples === 0) this._baseKE = ke;
    this._samples++;

    this._history.push(ke);
    if (this._history.length > 300) this._history.shift();
  }

  /** Energy drift as percentage relative to initial KE. */
  get drift(): number {
    if (this._baseKE === 0) return 0;
    const latest = this._history[this._history.length - 1] ?? 0;
    return Math.abs((latest - this._baseKE) / this._baseKE) * 100;
  }

  get latestKE(): number {
    return this._history[this._history.length - 1] ?? 0;
  }

  get history(): readonly number[] { return this._history; }

  reset() {
    this._history = [];
    this._baseKE  = 0;
    this._samples = 0;
  }
}
