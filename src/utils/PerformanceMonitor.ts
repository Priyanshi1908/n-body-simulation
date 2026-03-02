/** Rolling performance statistics */
export class PerformanceMonitor {
  private frameTimes: number[] = [];
  private gpuTimes:   number[] = [];
  private readonly len = 60;

  recordFrame(ms: number) {
    this.frameTimes.push(ms);
    if (this.frameTimes.length > this.len) this.frameTimes.shift();
  }

  recordGpu(ms: number) {
    this.gpuTimes.push(ms);
    if (this.gpuTimes.length > this.len) this.gpuTimes.shift();
  }

  get avgFrameMs(): number {
    if (!this.frameTimes.length) return 0;
    return this.frameTimes.reduce((a, b) => a + b, 0) / this.frameTimes.length;
  }

  get avgGpuMs(): number {
    if (!this.gpuTimes.length) return 0;
    return this.gpuTimes.reduce((a, b) => a + b, 0) / this.gpuTimes.length;
  }

  get fps(): number {
    const avg = this.avgFrameMs;
    return avg > 0 ? 1000 / avg : 0;
  }
}
