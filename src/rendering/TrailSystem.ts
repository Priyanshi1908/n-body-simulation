import { createShaderModule } from '../core/device.ts';
import { createUniformBuffer, writeBuffer } from '../core/buffers.ts';
import trailWGSL from './shaders/trail_fade.wgsl?raw';

export class TrailSystem {
  private device: GPUDevice;

  // Persistent trail texture (rgba16float)
  trailTex!:  GPUTexture;
  trailView!: GPUTextureView;

  private fadePipeline!:  GPURenderPipeline;
  private fadeBGL!:       GPUBindGroupLayout;
  private fadeParamBuf!:  GPUBuffer;
  private sampler:        GPUSampler;

  // Cached fade bind groups — rebuilt in setViews(), never per-frame
  private _trailAView?: GPUTextureView;
  private _bgA?: GPUBindGroup;
  private _bgB?: GPUBindGroup;

  decay = 0.97;

  constructor(device: GPUDevice) {
    this.device  = device;
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this._buildPipeline();
  }

  private _buildPipeline() {
    const { device } = this;
    const mod = createShaderModule(device, trailWGSL, 'trail_fade');

    this.fadeBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    this.fadePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.fadeBGL] }),
      vertex:    { module: mod, entryPoint: 'vs_main' },
      fragment:  { module: mod, entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    });

    this.fadeParamBuf = createUniformBuffer(device, 16, 'trail_params');
    this._writeDecay();
  }

  private _writeDecay() {
    writeBuffer(this.device, this.fadeParamBuf, new Float32Array([this.decay, 0, 0, 0]));
  }

  resize(width: number, height: number) {
    this.trailTex?.destroy();
    this.trailTex = this.device.createTexture({
      label: 'trail',
      size: [width, height, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.trailView = this.trailTex.createView();
  }

  setDecay(d: number) {
    this.decay = Math.max(0, Math.min(0.9999, d));
    this._writeDecay();
  }

  /** Pre-create cached bind groups for both ping-pong views. Call from Renderer.resize(). */
  setViews(trailAView: GPUTextureView, trailBView: GPUTextureView) {
    this._trailAView = trailAView;
    this._bgA = this.device.createBindGroup({
      layout: this.fadeBGL,
      entries: [
        { binding: 0, resource: { buffer: this.fadeParamBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: trailAView },
      ],
    });
    this._bgB = this.device.createBindGroup({
      layout: this.fadeBGL,
      entries: [
        { binding: 0, resource: { buffer: this.fadeParamBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: trailBView },
      ],
    });
  }

  /**
   * Encode the trail fade pass.
   * This reads the current trail texture and multiplies by decay,
   * writing into a temporary texture. After this, caller should draw
   * particles additively into the same trail texture.
   *
   * We use a copy trick: the render pass reads from a temp view
   * and writes back to the trail texture.
   *
   * Simpler approach: copy trail → tmp, then fade-draw tmp → trail.
   */
  encodeFade(encoder: GPUCommandEncoder) {
    this._writeDecay();

    // Read from trail texture itself — we need a temp copy approach
    // In WebGPU, can't read and write same texture simultaneously.
    // Solution: we maintain the trail as the OUTPUT of the pass.
    // The fade reads from the PREVIOUS frame's trail (which is the same texture,
    // but the render pass clears it to black first via loadOp:'clear' — NO).
    //
    // Correct approach: use two textures (ping-pong), or use a temporary copy.
    // For simplicity, we use the trail texture as-is — the fade pass reads from
    // the trail (via a separate bind group) and outputs to an intermediate HDR target.
    // The ParticleRenderer then draws into that intermediate, and we copy back.
    //
    // Here we just record the pass — actual ping-pong is handled in Renderer.ts.
  }

  /** Encode fade into trailView directly (using separate source). Uses cached bind groups. */
  encodeFadeFrom(encoder: GPUCommandEncoder, srcView: GPUTextureView, dstView: GPUTextureView, _width: number, _height: number) {
    const bg = srcView === this._trailAView ? this._bgA! : this._bgB!;

    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: dstView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
    });
    pass.setPipeline(this.fadePipeline);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
  }
}
