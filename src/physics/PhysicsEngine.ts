import { createShaderModule } from '../core/device.ts';
import { createStorageBuffer, createUniformBuffer, createReadbackBuffer, writeBuffer } from '../core/buffers.ts';
import forceTiledWGSL from './shaders/force_tiled.wgsl?raw';
import integrateWGSL  from './shaders/integrate.wgsl?raw';

// Yoshida 4th-order symplectic integrator coefficients
// Forest & Ruth (1990) / Yoshida (1990)
const CBRT2 = Math.cbrt(2);
const W1    = 1 / (2 - CBRT2);  //  1.3512071919596577
const W0    = -CBRT2 / (2 - CBRT2);  // -1.7024143839193153

// KDK substep sequence: drift c, kick d, drift c, kick d, drift c, kick d, drift c
const C = [W1 / 2, (W0 + W1) / 2, (W0 + W1) / 2, W1 / 2] as const;
const D = [W1, W0, W1] as const;

export interface PhysicsParams {
  N:           number;
  G:           number;
  softening:   number;
  dt:          number;
  useYoshida:  boolean;
}

export interface PhysicsBuffers {
  positions:  GPUBuffer;  // vec4f × N: xyz=pos, w=mass
  velocities: GPUBuffer;  // vec4f × N: xyz=vel
  forces:     GPUBuffer;  // vec4f × N: xyz=acc
}

export class PhysicsEngine {
  private device: GPUDevice;
  private params: PhysicsParams;

  // GPU buffers
  buffers!: PhysicsBuffers;
  private simParamsBuf!: GPUBuffer;

  // Pipelines
  private forcePipeline!: GPUComputePipeline;
  private integPipeline!: GPUComputePipeline;

  // Bind groups (one per unique uniform config)
  private forceBindGroup!: GPUBindGroup;
  private driftBindGroups: GPUBindGroup[] = [];
  private kickBindGroups:  GPUBindGroup[] = [];
  private driftBufs: GPUBuffer[] = [];
  private kickBufs:  GPUBuffer[] = [];

  // GPU timestamps
  private querySet:      GPUQuerySet | null = null;
  private timestampBuf:  GPUBuffer   | null = null;
  private readbackBuf:   GPUBuffer   | null = null;
  private hasTimestamps: boolean;

  lastGpuMs = 0;

  constructor(device: GPUDevice, params: PhysicsParams, hasTimestamps: boolean) {
    this.device        = device;
    this.params        = { ...params };
    this.hasTimestamps = hasTimestamps;
    this._init();
  }

  private _init() {
    const { device, params } = this;
    const N   = params.N;
    const sz  = N * 4 * Float32Array.BYTES_PER_ELEMENT; // N × vec4f

    // ── Allocate particle buffers ──
    this.buffers = {
      positions:  createStorageBuffer(device, sz, 'positions'),
      velocities: createStorageBuffer(device, sz, 'velocities'),
      forces:     createStorageBuffer(device, sz, 'forces'),
    };

    // ── Sim params uniform ──
    this.simParamsBuf = createUniformBuffer(device, 16, 'simParams');
    this._writeSimParams();

    // ── Compile shaders ──
    const forceMod    = createShaderModule(device, forceTiledWGSL, 'force_tiled');
    const integMod    = createShaderModule(device, integrateWGSL,  'integrate');

    // ── Force pipeline ──
    const forceBGL = device.createBindGroupLayout({
      label: 'force_bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.forcePipeline = device.createComputePipeline({
      label: 'force',
      layout: device.createPipelineLayout({ bindGroupLayouts: [forceBGL] }),
      compute: { module: forceMod, entryPoint: 'main' },
    });
    this.forceBindGroup = device.createBindGroup({
      label: 'force_bg',
      layout: forceBGL,
      entries: [
        { binding: 0, resource: { buffer: this.simParamsBuf } },
        { binding: 1, resource: { buffer: this.buffers.positions } },
        { binding: 2, resource: { buffer: this.buffers.forces } },
      ],
    });

    // ── Integrate pipeline: 3 bindings — params, src (read), dst (read_write) ──
    // DRIFT bind group: src=velocities, dst=positions
    // KICK  bind group: src=forces,     dst=velocities
    const integBGL = device.createBindGroupLayout({
      label: 'integ_bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.integPipeline = device.createComputePipeline({
      label: 'integrate',
      layout: device.createPipelineLayout({ bindGroupLayouts: [integBGL] }),
      compute: { module: integMod, entryPoint: 'main' },
    });

    // Pre-create per-substep uniform buffers for Yoshida coefficients
    this.driftBufs = C.map((c, idx) => {
      const buf = createUniformBuffer(device, 16, `drift_${idx}`);
      writeBuffer(device, buf, new Float32Array([N, c * params.dt, 0, 0]));
      return buf;
    });
    this.kickBufs = D.map((d, idx) => {
      const buf = createUniformBuffer(device, 16, `kick_${idx}`);
      writeBuffer(device, buf, new Float32Array([N, d * params.dt, 0, 0]));
      return buf;
    });

    // Leapfrog variants
    this.driftBufs.push((() => {
      const buf = createUniformBuffer(device, 16, 'leapfrog_drift');
      writeBuffer(device, buf, new Float32Array([N, 0.5 * params.dt, 0, 0]));
      return buf;
    })());
    this.kickBufs.push((() => {
      const buf = createUniformBuffer(device, 16, 'leapfrog_kick');
      writeBuffer(device, buf, new Float32Array([N, params.dt, 0, 0]));
      return buf;
    })());

    // Drift BGs: src=velocities (read), dst=positions (read_write)
    this.driftBindGroups = this.driftBufs.map(paramBuf => device.createBindGroup({
      layout: integBGL,
      entries: [
        { binding: 0, resource: { buffer: paramBuf } },
        { binding: 1, resource: { buffer: this.buffers.velocities } },
        { binding: 2, resource: { buffer: this.buffers.positions } },
      ],
    }));

    // Kick BGs: src=forces (read), dst=velocities (read_write)
    this.kickBindGroups = this.kickBufs.map(paramBuf => device.createBindGroup({
      layout: integBGL,
      entries: [
        { binding: 0, resource: { buffer: paramBuf } },
        { binding: 1, resource: { buffer: this.buffers.forces } },
        { binding: 2, resource: { buffer: this.buffers.velocities } },
      ],
    }));

    // ── Timestamps ──
    if (this.hasTimestamps) {
      this.querySet     = device.createQuerySet({ type: 'timestamp', count: 2 });
      this.timestampBuf = device.createBuffer({
        size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.readbackBuf  = createReadbackBuffer(device, 16, 'ts_readback');
    }
  }

  private _writeSimParams() {
    const { N, G, softening } = this.params;
    writeBuffer(this.device, this.simParamsBuf, new Float32Array([
      N, G, softening * softening, 0,
    ]));
  }

  updateParams(params: Partial<PhysicsParams>) {
    Object.assign(this.params, params);
    this._writeSimParams();

    // Rewrite per-substep coefficients if dt changed
    if (params.dt !== undefined) {
      const { N, dt } = this.params;
      C.forEach((c, i) => writeBuffer(this.device, this.driftBufs[i], new Float32Array([N, c * dt, 0, 0])));
      D.forEach((d, i) => writeBuffer(this.device, this.kickBufs[i],  new Float32Array([N, d * dt, 0, 0])));
      writeBuffer(this.device, this.driftBufs[4], new Float32Array([N, 0.5 * dt, 0, 0]));
      writeBuffer(this.device, this.kickBufs[3],  new Float32Array([N, dt, 0, 0]));
    }
  }

  /** Upload initial particle data to GPU. */
  upload(positions: Float32Array, velocities: Float32Array) {
    writeBuffer(this.device, this.buffers.positions,  positions);
    writeBuffer(this.device, this.buffers.velocities, velocities);
  }

  /** Encode one full physics step into the command encoder. */
  encodeStep(encoder: GPUCommandEncoder) {
    const N    = this.params.N;
    const wg   = Math.ceil(N / 64);   // force workgroups (TILE=64)
    const wgI  = Math.ceil(N / 256);  // integrate workgroups

    if (this.params.useYoshida) {
      this._encodeYoshida(encoder, wg, wgI);
    } else {
      this._encodeLeapfrog(encoder, wg, wgI);
    }
  }

  private _dispatchForce(pass: GPUComputePassEncoder, wg: number) {
    pass.setPipeline(this.forcePipeline);
    pass.setBindGroup(0, this.forceBindGroup);
    pass.dispatchWorkgroups(wg);
  }

  private _dispatchDrift(pass: GPUComputePassEncoder, bgIdx: number, wg: number) {
    pass.setPipeline(this.integPipeline);
    pass.setBindGroup(0, this.driftBindGroups[bgIdx]);
    pass.dispatchWorkgroups(wg);
  }

  private _dispatchKick(pass: GPUComputePassEncoder, bgIdx: number, wg: number) {
    pass.setPipeline(this.integPipeline);
    pass.setBindGroup(0, this.kickBindGroups[bgIdx]);
    pass.dispatchWorkgroups(wg);
  }

  private _encodeYoshida(encoder: GPUCommandEncoder, wgF: number, wgI: number) {
    const passDesc: GPUComputePassDescriptor = {};
    if (this.hasTimestamps && this.querySet) {
      passDesc.timestampWrites = { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    }

    const pass = encoder.beginComputePass(passDesc);
    // drift c1, force, kick d1, drift c2, force, kick d2, drift c3, force, kick d3, drift c4
    this._dispatchDrift(pass, 0, wgI); // c1
    this._dispatchForce(pass, wgF);
    this._dispatchKick(pass,  0, wgI); // d1
    this._dispatchDrift(pass, 1, wgI); // c2
    this._dispatchForce(pass, wgF);
    this._dispatchKick(pass,  1, wgI); // d2
    this._dispatchDrift(pass, 2, wgI); // c3
    this._dispatchForce(pass, wgF);
    this._dispatchKick(pass,  2, wgI); // d3
    this._dispatchDrift(pass, 3, wgI); // c4
    pass.end();

    this._resolveTimestamps(encoder);
  }

  private _encodeLeapfrog(encoder: GPUCommandEncoder, wgF: number, wgI: number) {
    const passDesc: GPUComputePassDescriptor = {};
    if (this.hasTimestamps && this.querySet) {
      passDesc.timestampWrites = { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    }

    const pass = encoder.beginComputePass(passDesc);
    this._dispatchDrift(pass, 4, wgI); // 0.5*dt
    this._dispatchForce(pass, wgF);
    this._dispatchKick(pass,  3, wgI); // dt
    this._dispatchDrift(pass, 4, wgI); // 0.5*dt
    pass.end();

    this._resolveTimestamps(encoder);
  }

  private _resolveTimestamps(encoder: GPUCommandEncoder) {
    if (!this.hasTimestamps || !this.querySet || !this.timestampBuf || !this.readbackBuf) return;
    encoder.resolveQuerySet(this.querySet, 0, 2, this.timestampBuf, 0);
    encoder.copyBufferToBuffer(this.timestampBuf, 0, this.readbackBuf, 0, 16);
  }

  /** Read GPU timer result (async, call after queue.submit). */
  async readGpuMs(): Promise<number> {
    if (!this.readbackBuf) return 0;
    await this.readbackBuf.mapAsync(GPUMapMode.READ);
    const data = new BigUint64Array(this.readbackBuf.getMappedRange());
    const ns   = Number(data[1] - data[0]);
    this.readbackBuf.unmap();
    this.lastGpuMs = ns / 1e6;
    return this.lastGpuMs;
  }

  get N(): number { return this.params.N; }
}
