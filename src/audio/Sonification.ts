/**
 * Orbital Sonification — maps simulation state to ambient sound.
 * Uses Web Audio API to create a drone that responds to kinetic energy.
 */
export class Sonification {
  private ctx:        AudioContext | null = null;
  private oscillators: OscillatorNode[] = [];
  private gainNode:   GainNode | null = null;
  private masterGain: GainNode | null = null;
  private enabled = false;

  toggle() {
    if (this.enabled) {
      this._stop();
    } else {
      this._start();
    }
  }

  private _start() {
    this.ctx = new AudioContext();
    const { ctx } = this;

    this.masterGain = ctx.createGain();
    this.masterGain.gain.setValueAtTime(0.0, ctx.currentTime);
    this.masterGain.gain.linearRampToValueAtTime(0.15, ctx.currentTime + 2);
    this.masterGain.connect(ctx.destination);

    // Reverb via delay network
    const delay = ctx.createDelay(2.0);
    delay.delayTime.value = 0.8;
    const fbGain = ctx.createGain();
    fbGain.gain.value = 0.3;
    delay.connect(fbGain);
    fbGain.connect(delay);
    delay.connect(this.masterGain);

    this.gainNode = ctx.createGain();
    this.gainNode.gain.value = 0.4;
    this.gainNode.connect(delay);
    this.gainNode.connect(this.masterGain);

    // Drone oscillators: rich chord
    const freqs = [55, 82.4, 110, 164.8, 220]; // A1, E2, A2, E3, A3
    this.oscillators = freqs.map((freq, i) => {
      const osc = ctx.createOscillator();
      osc.type = i % 2 === 0 ? 'sine' : 'triangle';
      osc.frequency.value = freq;

      const g = ctx.createGain();
      g.gain.value = 0.15 / (i + 1);
      osc.connect(g);
      g.connect(this.gainNode!);
      osc.start();
      return osc;
    });

    this.enabled = true;
  }

  private _stop() {
    if (!this.ctx) return;
    this.masterGain?.gain.linearRampToValueAtTime(0, this.ctx.currentTime + 0.5);
    setTimeout(() => {
      this.oscillators.forEach(o => { try { o.stop(); } catch { /* already stopped */ } });
      this.oscillators = [];
      this.ctx?.close();
      this.ctx = null;
    }, 600);
    this.enabled = false;
  }

  /** Update oscillator frequencies and amplitude from simulation state. */
  update(avgSpeed: number, totalKE: number) {
    if (!this.enabled || !this.ctx || !this.gainNode) return;

    // Amplitude from KE (log scale)
    const amp  = Math.min(0.8, Math.log1p(totalKE / 1000) * 0.1);
    this.gainNode.gain.setTargetAtTime(amp, this.ctx.currentTime, 0.5);

    // Detune based on average speed — creates cosmic wobble
    this.oscillators.forEach((osc, i) => {
      const detune = Math.sin(this.ctx!.currentTime * 0.1 + i) * avgSpeed * 3;
      osc.detune.setTargetAtTime(detune, this.ctx!.currentTime, 0.3);
    });
  }

  get isEnabled() { return this.enabled; }
}
