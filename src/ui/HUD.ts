export class HUD {
  private fps      = document.getElementById('hud-fps')!;
  private nEl      = document.getElementById('hud-n')!;
  private intgEl   = document.getElementById('hud-integrator')!;
  private gpuEl    = document.getElementById('hud-gpu')!;
  private energyEl = document.getElementById('hud-energy')!;
  private memEl    = document.getElementById('hud-mem')!;

  update(data: {
    fps:         number;
    N:           number;
    integrator:  string;
    gpuMs:       number;
    energyDrift: number;
    memLine:     string;
    memWarn:     boolean;
  }) {
    this.fps.textContent    = data.fps.toFixed(0);
    this.nEl.textContent    = data.N.toLocaleString();
    this.intgEl.textContent = data.integrator;
    this.gpuEl.textContent  = `${data.gpuMs.toFixed(1)} ms`;

    const drift = data.energyDrift;
    this.energyEl.textContent = `${drift.toFixed(3)} %`;
    this.energyEl.style.color = drift > 1.0 ? '#ff4466' : drift > 0.1 ? '#f6d860' : '#38d9f5';

    this.memEl.textContent = data.memLine;
    this.memEl.style.color = data.memWarn ? '#f6d860' : '#38d9f5';
  }
}
