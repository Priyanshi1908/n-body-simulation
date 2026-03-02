import { createShaderModule } from '../core/device.ts';
import { createUniformBuffer, writeBuffer } from '../core/buffers.ts';
import particlesWGSL from './shaders/particles.wgsl?raw';
import { PhysicsBuffers } from '../physics/PhysicsEngine.ts';

// RenderParams layout — 160 bytes
// proj(64) + view(64) + screen_size(8) + particle_scale(4) + max_speed(4) + time(4) + _pad(12)
const RP_SIZE = 160;
const RP_FLOATS = RP_SIZE / 4;

export class ParticleRenderer {
  private device:   GPUDevice;
  private pipeline: GPURenderPipeline;
  private bgl:      GPUBindGroupLayout;
  private rpBuf: GPUBuffer;
  private rpData = new Float32Array(RP_FLOATS);

  private bindGroup!: GPUBindGroup;
  private N = 0;

  // Public tunable
  particleScale = 3.0;
  maxSpeed      = 5.0;

  constructor(device: GPUDevice, targetFormat: GPUTextureFormat = 'rgba16float') {
    this.device  = device;
    this.rpBuf   = createUniformBuffer(device, RP_SIZE, 'render_params');

    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    const mod = createShaderModule(device, particlesWGSL, 'particles');
    this.pipeline = device.createRenderPipeline({
      label: 'particles',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgl] }),
      vertex:   { module: mod, entryPoint: 'vs_main' },
      fragment: {
        module: mod,
        entryPoint: 'fs_main',
        targets: [{
          format: targetFormat,
          blend: {
            // Additive blending — many dim particles sum to bright core
            color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  /** Call after physics buffers are (re)created. */
  setBuffers(buffers: PhysicsBuffers, N: number) {
    this.N = N;
    this.bindGroup = this.device.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.rpBuf } },
        { binding: 1, resource: { buffer: buffers.positions } },
        { binding: 2, resource: { buffer: buffers.velocities } },
      ],
    });
  }

  /** Update camera uniforms and write to GPU. */
  updateParams(proj: Float32Array, view: Float32Array, screenW: number, screenH: number, time: number) {
    const d = this.rpData;
    d.set(proj, 0);        // offset 0, 16 floats
    d.set(view, 16);       // offset 64, 16 floats
    d[32] = screenW;       // offset 128
    d[33] = screenH;       // offset 132
    d[34] = this.particleScale;
    d[35] = this.maxSpeed;
    d[36] = time;
    // d[37..39] = pad
    writeBuffer(this.device, this.rpBuf, d);
  }

  /** Encode the particle draw call. Call inside a render pass with the trail texture as target. */
  encode(pass: GPURenderPassEncoder) {
    if (!this.bindGroup || this.N === 0) return;
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(6, this.N);  // 6 verts × N instances
  }
}
