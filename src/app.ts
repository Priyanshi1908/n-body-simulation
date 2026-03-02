import { initWebGPU } from './core/device.ts';
import { GameLoop } from './core/loop.ts';
import { PhysicsEngine } from './physics/PhysicsEngine.ts';
import { buildScene, SceneName } from './physics/InitialConditions.ts';
import { EnergyMonitor } from './physics/EnergyMonitor.ts';
import { Renderer } from './rendering/Renderer.ts';
import { Camera } from './rendering/Camera.ts';
import { HUD } from './ui/HUD.ts';
import { RooflineDisplay } from './ui/RooflineDisplay.ts';
import { NarrativeSystem } from './ui/NarrativeSystem.ts';
import { MouseHandler } from './input/MouseHandler.ts';
import { TouchHandler } from './input/TouchHandler.ts';
import { GyroscopeHandler } from './input/GyroscopeHandler.ts';
import { PerformanceMonitor } from './utils/PerformanceMonitor.ts';
import { Sonification } from './audio/Sonification.ts';
import { downloadScreenshot } from './utils/Export.ts';
import { loadStateFromURL, saveStateToURL, SimState } from './utils/URLState.ts';
import { AdaptiveQuality } from './core/capabilities.ts';
import { MemoryGuard, MemorySnapshot } from './utils/MemoryGuard.ts';

export class App {
  private canvas:    HTMLCanvasElement;
  private physics!:  PhysicsEngine;
  private renderer!: Renderer;
  private camera:    Camera;
  private loop:      GameLoop;
  private energy:    EnergyMonitor;
  private hud:       HUD;
  private roofline:  RooflineDisplay;
  private narrative: NarrativeSystem;
  private perf:      PerformanceMonitor;
  private sound:     Sonification;
  private quality:   AdaptiveQuality;
  private gyro:      GyroscopeHandler;

  // CPU-side readback arrays (for energy monitor — updated rarely)
  private cpuPos!: Float32Array;
  private cpuVel!: Float32Array;
  private readbackBuf!: GPUBuffer;
  private readbackVelBuf!: GPUBuffer;

  private state: SimState;
  private device!: GPUDevice;
  private hasTimestamps = false;
  private _resizeTimer = 0;

  // Memory watchdog — conservative thresholds for Apple Silicon unified memory
  private memGuard   = new MemoryGuard(150, 500);
  private lastMemSnap: MemorySnapshot = { gpuMB: 0, jsMB: -1, totalMB: 0 };

  private loadingEl = document.getElementById('loading')!;
  private loadingText = document.getElementById('loading-text')!;
  private loadingSub = document.getElementById('loading-sub')!;

  constructor() {
    this.canvas = document.getElementById('canvas') as HTMLCanvasElement;
    this.camera = new Camera();
    this.energy = new EnergyMonitor();
    this.hud    = new HUD();
    this.roofline = new RooflineDisplay();
    this.narrative = new NarrativeSystem();
    this.perf = new PerformanceMonitor();
    this.sound = new Sonification();
    this.quality = new AdaptiveQuality('medium'); // start conservative, step up if GPU allows
    this.gyro = new GyroscopeHandler(this.camera);

    this.state = loadStateFromURL();

    this.loop = new GameLoop(this._onFrame);

    // Wire memory watchdog — fires once if GPU > 150 MB or total > 500 MB.
    this.memGuard.onExceed = (snap) => this._emergencyStop(snap);
  }

  async init() {
    this._setLoading('Requesting GPU adapter…', 'Checking WebGPU support');

    let ctx: GPUCanvasContext;
    try {
      const result = await initWebGPU(this.canvas);
      ctx = result.ctx;
      this.device = result.gpu.device;
      this.hasTimestamps = result.gpu.hasTimestamps;

      this._setLoading('Compiling shaders…', `GPU: ${result.gpu.hasF16 ? 'float16 ✓' : 'float32'} | Timestamps: ${result.gpu.hasTimestamps ? '✓' : '✗'}`);

      // ── Create renderer ──
      this.renderer = new Renderer(this.device, result.gpu.canvasFormat, ctx);

      // ── Initial resize ──
      this._resize();
      // Debounce resize to prevent rapid texture reallocation cascade during window dragging
      window.addEventListener('resize', () => {
        clearTimeout(this._resizeTimer);
        this._resizeTimer = window.setTimeout(() => this._resize(), 200);
      });

      // ── Load first scene ──
      this._setLoading('Generating initial conditions…', `N = ${this.state.N.toLocaleString()}`);
      this._loadScene(this.state.scene);

      // ── Input ──
      new MouseHandler(this.canvas, this.camera);
      new TouchHandler(this.canvas, this.camera);

      // ── UI wiring ──
      this._wireUI();

      // ── Adaptive quality ──
      this.quality.onTierChange = (config) => {
        this.state.N = config.N;
        this._loadScene(this.state.scene);
      };

      this._hideLoading();

    } catch (err) {
      console.error('WebGPU init failed:', err);
      document.getElementById('loading')!.classList.add('hidden');
      document.getElementById('no-webgpu')!.classList.remove('hidden');
      return;
    }

    this.loop.start();
  }

  private _setLoading(title: string, sub: string) {
    this.loadingText.textContent = title;
    this.loadingSub.textContent  = sub;
  }

  private _hideLoading() {
    this.loadingEl.classList.add('hidden');
  }

  private _loadScene(name: SceneName) {
    const { N, G } = this.state;

    const ic = buildScene(name, { N, G });

    // Explicitly destroy old GPU buffers — do not rely on GC.
    // Each scene reload allocates fresh GPU buffers; stale ones must be freed
    // immediately to avoid accumulating MB of GPU memory across reloads.
    if (this.physics) {
      this.physics.buffers.positions.destroy();
      this.physics.buffers.velocities.destroy();
      this.physics.buffers.forces.destroy();
    }
    // Destroy stale readback buffers (new ones are created below).
    // Any in-flight mapAsync on these will reject, caught by the .catch() handler.
    (this.readbackBuf    as GPUBuffer | undefined)?.destroy();
    (this.readbackVelBuf as GPUBuffer | undefined)?.destroy();

    this.physics = new PhysicsEngine(
      this.device,
      { N, G, softening: this.state.softening, dt: this.state.dt, useYoshida: this.state.yoshida },
      this.hasTimestamps,
    );

    this.physics.upload(ic.positions, ic.velocities);
    this.renderer.setBuffers(this.physics.buffers, N);
    this.renderer.particles.particleScale = this.state.size;
    this.renderer.config.bloomStrength    = this.state.bloom;
    this.renderer.trails.setDecay(this.state.trails);

    // CPU readback buffers for energy monitor
    const byteSize = N * 4 * 4;
    this.readbackBuf    = this.device.createBuffer({ size: byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.readbackVelBuf = this.device.createBuffer({ size: byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.cpuPos = new Float32Array(N * 4);
    this.cpuVel = new Float32Array(N * 4);

    this.energy.reset();
    this.camera.target.fill(0);
    this.camera.radius = 480;
    this.state.scene = name;
    saveStateToURL(this.state);

    // Update watchdog with new total GPU allocation (textures + particle buffers).
    this.memGuard.setGpuBytes(this._estimateGpuBytes());
    this.lastMemSnap = this.memGuard.check();
  }

  private _resize() {
    const dpr = Math.min(window.devicePixelRatio, 2);
    let w = Math.floor(window.innerWidth  * dpr);
    let h = Math.floor(window.innerHeight * dpr);

    // Hard cap on canvas pixels to prevent OOM on Retina displays.
    // rgba16float × ~5 full-res framebuffers: 1920×1200×8×5 ≈ 92MB — safe.
    // Without this, a 5120×3200 canvas (DPR=2 MBP) creates ~568MB of GPU textures
    // in unified memory, triggering system-wide memory pressure and a kernel crash.
    const MAX_PIXELS = 1920 * 1200;
    if (w * h > MAX_PIXELS) {
      const scale = Math.sqrt(MAX_PIXELS / (w * h));
      w = Math.floor(w * scale);
      h = Math.floor(h * scale);
    }

    this.canvas.width  = w;
    this.canvas.height = h;
    this.renderer.resize(w, h);

    // Report new GPU allocation to watchdog and check immediately.
    this.memGuard.setGpuBytes(this._estimateGpuBytes());
    this.lastMemSnap = this.memGuard.check();
  }

  private _lastGpuReadFrame = -999;

  private _onFrame = async (dt: number, elapsed: number, frame: number) => {
    const startMs = performance.now();

    // ── Physics step ──
    const encoder = this.device.createCommandEncoder();
    this.physics.encodeStep(encoder);

    // ── Render ──
    this.camera.update(dt, this.canvas.width / this.canvas.height);
    this.renderer.encodeFrame(encoder, this.camera, elapsed);

    // ── CPU readback for energy (every 180 frames) ──
    if (frame % 180 === 0) {
      encoder.copyBufferToBuffer(this.physics.buffers.positions,  0, this.readbackBuf,    0, this.cpuPos.byteLength);
      encoder.copyBufferToBuffer(this.physics.buffers.velocities, 0, this.readbackVelBuf, 0, this.cpuVel.byteLength);
    }

    this.device.queue.submit([encoder.finish()]);

    // ── Async GPU timer readback ──
    let gpuMs = this.physics.lastGpuMs;
    if (this.hasTimestamps && frame - this._lastGpuReadFrame > 10) {
      this._lastGpuReadFrame = frame;
      this.physics.readGpuMs().then(ms => {
        this.perf.recordGpu(ms);
        this.roofline.update({
          N: this.state.N,
          gpuMs: ms,
          useYoshida: this.state.yoshida,
          tileSize: 64,
        });
      });
    }

    // ── Energy readback ──
    if (frame % 180 === 0) {
      this.readbackBuf.mapAsync(GPUMapMode.READ).then(() => {
        this.cpuPos.set(new Float32Array(this.readbackBuf.getMappedRange()));
        this.readbackBuf.unmap();
        return this.readbackVelBuf.mapAsync(GPUMapMode.READ);
      }).then(() => {
        this.cpuVel.set(new Float32Array(this.readbackVelBuf.getMappedRange()));
        this.readbackVelBuf.unmap();

        const ke = this.energy.computeKE(this.cpuPos, this.cpuVel, this.state.N);
        this.energy.record(ke);

        // Update sound
        let avgSpeed = 0;
        for (let i = 0; i < this.state.N; i++) {
          const vx = this.cpuVel[i*4], vy = this.cpuVel[i*4+1], vz = this.cpuVel[i*4+2];
          avgSpeed += Math.sqrt(vx*vx + vy*vy + vz*vz);
        }
        avgSpeed /= this.state.N;
        this.sound.update(avgSpeed, ke);

        // Narrative analysis
        if (frame % 360 === 0) {
          this.narrative.analyse(this.cpuPos, this.cpuVel, this.state.N, this.state.G, frame);
        }
      }).catch(() => { /* buffer may be in use */ });
    }

    // ── Frame stats ──
    const frameMs = performance.now() - startMs;
    this.perf.recordFrame(frameMs);
    this.quality.update(frameMs);

    // ── Memory watchdog (every 60 frames, ~1 s at 60fps) ──
    // GPU estimate is stable between resize/loadScene; JS heap check catches leaks.
    if (frame % 60 === 0) {
      this.lastMemSnap = this.memGuard.check();
    }

    // ── HUD update (every 10 frames) ──
    if (frame % 10 === 0) {
      this.hud.update({
        fps:         this.perf.fps,
        N:           this.state.N,
        integrator:  this.state.yoshida ? 'Yoshida 4th' : 'Leapfrog',
        gpuMs:       this.perf.avgGpuMs,
        energyDrift: this.energy.drift,
        memLine:     this.memGuard.hudLine(this.lastMemSnap),
        memWarn:     this.memGuard.isWarning(this.lastMemSnap),
      });
    }

    void dt; void gpuMs;
  };

  private _wireUI() {
    // ── Scene buttons ──
    document.querySelectorAll('.scene-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.scene-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        const scene = (btn as HTMLElement).dataset.scene as SceneName;
        this.state.scene = scene;
        this._loadScene(scene);
      });
    });

    // ── Sliders ──
    const slider = (id: string, valId: string, precision: number, cb: (v: number) => void) => {
      const el = document.getElementById(id) as HTMLInputElement;
      const vl = document.getElementById(valId)!;
      el.addEventListener('input', () => {
        const v = parseFloat(el.value);
        vl.textContent = v.toFixed(precision);
        cb(v);
        saveStateToURL(this.state);
      });
    };

    slider('slider-n',      'val-n',      0, v => {
      this.state.N = Math.round(v / 512) * 512;
      this._loadScene(this.state.scene);
    });
    slider('slider-g',      'val-g',      1, v => { this.state.G = v; this.physics.updateParams({ G: v }); });
    slider('slider-soft',   'val-soft',   1, v => { this.state.softening = v; this.physics.updateParams({ softening: v }); });
    slider('slider-dt',     'val-dt',     2, v => { this.state.dt = v; this.physics.updateParams({ dt: v }); });
    slider('slider-size',   'val-size',   1, v => { this.state.size = v; this.renderer.particles.particleScale = v; });
    slider('slider-bloom',  'val-bloom',  2, v => { this.state.bloom = v; this.renderer.config.bloomStrength = v; });
    slider('slider-trails', 'val-trails', 2, v => { this.state.trails = v; this.renderer.trails.setDecay(v); });

    // ── Checkboxes ──
    const toggle = (id: string, cb: (v: boolean) => void) => {
      const el = document.getElementById(id) as HTMLInputElement;
      el.addEventListener('change', () => cb(el.checked));
    };
    toggle('toggle-yoshida',    v => { this.state.yoshida = v; this.physics.updateParams({ useYoshida: v }); });
    toggle('toggle-auto-orbit', v => { this.camera.autoOrbit = v; });
    toggle('toggle-gyro',       async v => {
      if (v) {
        const ok = await this.gyro.enable();
        if (!ok) (document.getElementById('toggle-gyro') as HTMLInputElement).checked = false;
      } else {
        this.gyro.disable();
      }
    });

    // ── Buttons ──
    document.getElementById('btn-reset')?.addEventListener('click', () => this._loadScene(this.state.scene));
    document.getElementById('btn-screenshot')?.addEventListener('click', () => downloadScreenshot(this.canvas));
    document.getElementById('sound-toggle')?.addEventListener('click', () => {
      this.sound.toggle();
      document.getElementById('sound-toggle')?.classList.toggle('active', this.sound.isEnabled);
    });

    // ── Panel collapse ──
    const panel = document.getElementById('panel')!;
    const panelBtn = document.getElementById('panel-toggle')!;
    panelBtn.addEventListener('click', () => {
      panel.classList.toggle('collapsed');
      panelBtn.textContent = panel.classList.contains('collapsed') ? '›' : '‹';
    });

    // ── Mobile: tap header to open panel ──
    document.getElementById('panel-header')?.addEventListener('click', () => {
      if (window.innerWidth <= 768) {
        panel.classList.toggle('open');
        panel.classList.toggle('collapsed', !panel.classList.contains('open'));
      }
    });

    // Set initial slider values from state
    (document.getElementById('slider-n')      as HTMLInputElement).value = String(this.state.N);
    (document.getElementById('val-n')!).textContent = String(this.state.N);
    (document.getElementById('slider-g')      as HTMLInputElement).value = String(this.state.G);
    (document.getElementById('slider-soft')   as HTMLInputElement).value = String(this.state.softening);
    (document.getElementById('slider-dt')     as HTMLInputElement).value = String(this.state.dt);
    (document.getElementById('slider-size')   as HTMLInputElement).value = String(this.state.size);
    (document.getElementById('slider-bloom')  as HTMLInputElement).value = String(this.state.bloom);
    (document.getElementById('slider-trails') as HTMLInputElement).value = String(this.state.trails);
    (document.getElementById('toggle-yoshida') as HTMLInputElement).checked = this.state.yoshida;

    // Mark active scene button
    document.querySelectorAll('.scene-btn').forEach(btn => {
      (btn as HTMLElement).classList.toggle('active', (btn as HTMLElement).dataset.scene === this.state.scene);
    });
  }

  /**
   * Analytically compute total estimated GPU memory in bytes.
   *
   * Covers every allocation we make:
   *   - 4 full-resolution rgba16float framebuffers (hdr, trailA, trailB, bg)
   *   - Bloom mip chain (numBloomLevels rgba16float textures)
   *   - Physics particle buffers (positions + velocities + forces)
   *   - CPU readback buffers (positions + velocities)
   *
   * On Apple Silicon (unified memory) this IS system RAM, so the estimate
   * directly predicts system memory pressure.
   */
  private _estimateGpuBytes(): number {
    const w = this.canvas.width;
    const h = this.canvas.height;
    const fp16px = 8; // bytes per pixel for rgba16float

    // Full-res framebuffers: hdr + trailA + trailB + bgTex
    let bytes = w * h * fp16px * 4;

    // Bloom mip chain — level 0 is full-res, each subsequent level is half
    const levels = this.renderer?.config.numBloomLevels ?? 4;
    let bw = w, bh = h;
    for (let i = 0; i < levels; i++) {
      bytes += Math.max(1, bw) * Math.max(1, bh) * fp16px;
      bw = Math.floor(bw / 2);
      bh = Math.floor(bh / 2);
    }

    // Particle buffers: positions + velocities + forces (vec4f × N each)
    const N = this.state?.N ?? 0;
    bytes += N * 16 * 3;

    // Readback buffers (positions + velocities)
    bytes += N * 16 * 2;

    return bytes;
  }

  /** Stop the simulation immediately and show the OOM overlay. */
  private _emergencyStop(snap: MemorySnapshot): void {
    this.loop.stop();

    const detail = document.getElementById('mem-oom-detail');
    if (detail) {
      const js = snap.jsMB >= 0 ? ` | JS heap: ${snap.jsMB.toFixed(0)} MB` : '';
      detail.textContent =
        `GPU (est.): ${snap.gpuMB.toFixed(0)} MB${js} | Total: ${snap.totalMB.toFixed(0)} MB` +
        ` | Limit: GPU ${this.memGuard.gpuThresholdMB} MB / Total ${this.memGuard.totalThresholdMB} MB`;
    }

    document.getElementById('mem-oom')!.classList.remove('hidden');
    console.error('[MemoryGuard] Emergency stop — memory thresholds exceeded:', snap);
  }

}
