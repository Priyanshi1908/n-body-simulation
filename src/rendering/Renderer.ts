import { createShaderModule } from '../core/device.ts';
import { createUniformBuffer, writeBuffer } from '../core/buffers.ts';
import { BloomPipeline } from './BloomPipeline.ts';
import { TrailSystem } from './TrailSystem.ts';
import { ParticleRenderer } from './ParticleRenderer.ts';
import { Camera } from './Camera.ts';
import { PhysicsBuffers } from '../physics/PhysicsEngine.ts';
import compositeWGSL  from './shaders/composite.wgsl?raw';
import backgroundWGSL from './shaders/background.wgsl?raw';

export interface RendererConfig {
  bloomStrength: number;
  exposure:      number;
  numBloomLevels: number;
}

export class Renderer {
  private device:         GPUDevice;
  private canvasFormat:   GPUTextureFormat;
  private ctx:            GPUCanvasContext;

  // Sub-systems
  bloom:    BloomPipeline;
  trails:   TrailSystem;
  particles: ParticleRenderer;

  // HDR framebuffer — particles rendered here then fed to bloom + trails
  private hdrTex!:  GPUTexture;
  private hdrView!: GPUTextureView;

  // Trail ping-pong textures (A and B)
  private trailA!: GPUTexture; private trailAView!: GPUTextureView;
  private trailB!: GPUTexture; private trailBView!: GPUTextureView;
  private trailPing = true; // if true: read A, write B; then swap

  // Composite pipeline
  private compositePipeline!: GPURenderPipeline;
  private compositeBGL!: GPUBindGroupLayout;
  private compositeParamBuf: GPUBuffer;
  private sampler: GPUSampler;
  // Cached composite bind groups (A = uses trailBView, B = uses trailAView); rebuilt on resize
  private _compositeParams = new Float32Array(4);
  private _compositeBGA?: GPUBindGroup; // dst=trailB (trailPing was true before flip)
  private _compositeBGB?: GPUBindGroup; // dst=trailA (trailPing was false before flip)

  // Background
  private bgPipeline!: GPURenderPipeline;
  private bgBGL!:      GPUBindGroupLayout;
  private bgTex!:      GPUTexture;
  private bgView!:     GPUTextureView;
  private bgParamBuf:  GPUBuffer;
  private bgDirty = true;
  private _bgBindGroup?: GPUBindGroup; // cached — bgParamBuf never changes identity

  private width  = 0;
  private height = 0;

  config: RendererConfig = { bloomStrength: 0.95, exposure: 1.0, numBloomLevels: 4 };

  constructor(device: GPUDevice, canvasFormat: GPUTextureFormat, ctx: GPUCanvasContext) {
    this.device       = device;
    this.canvasFormat = canvasFormat;
    this.ctx          = ctx;

    this.sampler  = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.bloom    = new BloomPipeline(device);
    this.trails   = new TrailSystem(device);
    this.particles = new ParticleRenderer(device);

    this.compositeParamBuf = createUniformBuffer(device, 16, 'composite_params');
    this.bgParamBuf        = createUniformBuffer(device, 80, 'bg_params');

    this._buildCompositePipeline();
    this._buildBgPipeline();
  }

  private _buildCompositePipeline() {
    const { device } = this;
    const mod = createShaderModule(device, compositeWGSL, 'composite');

    this.compositeBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    this.compositePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.compositeBGL] }),
      vertex:    { module: mod, entryPoint: 'vs_main' },
      fragment:  { module: mod, entryPoint: 'fs_main', targets: [{ format: this.canvasFormat }] },
      primitive: { topology: 'triangle-list' },
    });
  }

  private _buildBgPipeline() {
    const { device } = this;
    const mod = createShaderModule(device, backgroundWGSL, 'background');

    this.bgBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });

    this.bgPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgBGL] }),
      vertex:    { module: mod, entryPoint: 'vs_main' },
      fragment:  { module: mod, entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    });

    // bgParamBuf is stable across frames — pre-create bind group once
    this._bgBindGroup = device.createBindGroup({
      layout: this.bgBGL,
      entries: [{ binding: 0, resource: { buffer: this.bgParamBuf } }],
    });
  }

  resize(width: number, height: number) {
    if (this.width === width && this.height === height) return;
    this.width  = width;
    this.height = height;

    this.hdrTex?.destroy();
    this.trailA?.destroy();
    this.trailB?.destroy();
    this.bgTex?.destroy();

    const hdrDesc = (label: string): GPUTextureDescriptor => ({
      label, size: [width, height, 1], format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });

    this.hdrTex  = this.device.createTexture(hdrDesc('hdr'));
    this.hdrView = this.hdrTex.createView();

    this.trailA = this.device.createTexture(hdrDesc('trail_a'));
    this.trailB = this.device.createTexture(hdrDesc('trail_b'));
    this.trailAView = this.trailA.createView();
    this.trailBView = this.trailB.createView();

    this.bgTex  = this.device.createTexture(hdrDesc('bg'));
    this.bgView = this.bgTex.createView();

    this.bloom.resize(width, height, this.config.numBloomLevels, this.hdrView);
    this.trails.setViews(this.trailAView, this.trailBView);

    // Pre-create composite bind groups — one per ping-pong state
    const makeCompositeBG = (trailView: GPUTextureView) => this.device.createBindGroup({
      layout: this.compositeBGL,
      entries: [
        { binding: 0, resource: { buffer: this.compositeParamBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: trailView },
        { binding: 3, resource: this.bloom.outputView },
        { binding: 4, resource: this.bgView },
      ],
    });
    this._compositeBGA = makeCompositeBG(this.trailBView); // dst=B when original ping=true
    this._compositeBGB = makeCompositeBG(this.trailAView); // dst=A when original ping=false

    this.bgDirty = true;
  }

  setBuffers(buffers: PhysicsBuffers, N: number) {
    this.particles.setBuffers(buffers, N);
  }

  encodeFrame(
    encoder: GPUCommandEncoder,
    camera: Camera,
    time: number,
  ) {
    const { width, height } = this;
    const aspect = width / height;

    // ── Update camera uniforms ──
    this.particles.updateParams(camera.proj, camera.view, width, height, time);

    // ── Render background (once per resize) ──
    if (this.bgDirty) {
      this._encodeBg(encoder, time);
      this.bgDirty = false;
    }

    // ── Ping-pong trail system ──
    // Read: whichever buffer was last written
    // Write: the other buffer
    const srcTrail = this.trailPing ? this.trailAView : this.trailBView;
    const dstTrail = this.trailPing ? this.trailBView : this.trailAView;
    this.trailPing = !this.trailPing;

    // ── Fade trail into dst ──
    this.trails.encodeFadeFrom(encoder, srcTrail, dstTrail, width, height);

    // ── Draw particles into dst trail (additive) ──
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: dstTrail,
          loadOp: 'load',  // keep faded content
          storeOp: 'store',
        }],
      });
      this.particles.encode(pass);
      pass.end();
    }

    // ── Draw particles into HDR for bloom ──
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: this.hdrView, loadOp: 'clear', storeOp: 'store', clearValue: { r:0, g:0, b:0, a:0 } }],
      });
      this.particles.encode(pass);
      pass.end();
    }

    // ── Bloom ──
    this.bloom.encode(encoder);

    // ── Composite → swapchain ──
    // trailPing was flipped above; !trailPing recovers the original (pre-flip) value
    this._encodeComposite(encoder, !this.trailPing);

    void aspect;
  }

  private _encodeBg(encoder: GPUCommandEncoder, time: number) {
    // Write identity inv-proj-view (background doesn't need 3D transform)
    const ident = new Float32Array(16);
    ident[0] = ident[5] = ident[10] = ident[15] = 1;
    const data = new Float32Array(20);
    data.set(ident, 0);
    data[16] = time;
    writeBuffer(this.device, this.bgParamBuf, data);

    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.bgView, loadOp: 'clear', storeOp: 'store', clearValue: { r:0, g:0, b:0, a:1 } }],
    });
    pass.setPipeline(this.bgPipeline);
    pass.setBindGroup(0, this._bgBindGroup!);
    pass.draw(3);
    pass.end();
  }

  private _encodeComposite(encoder: GPUCommandEncoder, trailWasPingTrue: boolean) {
    // Update params in-place (no allocation)
    this._compositeParams[0] = this.config.bloomStrength;
    this._compositeParams[1] = this.config.exposure;
    this._compositeParams[2] = 0;
    this._compositeParams[3] = 0;
    writeBuffer(this.device, this.compositeParamBuf, this._compositeParams);

    // Select cached bind group based on which trail texture was the render destination
    const bg = trailWasPingTrue ? this._compositeBGA! : this._compositeBGB!;

    const swapView = this.ctx.getCurrentTexture().createView();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: swapView, loadOp: 'clear', storeOp: 'store', clearValue: { r:0, g:0, b:0, a:1 } }],
    });
    pass.setPipeline(this.compositePipeline);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
  }

  updateBg() { this.bgDirty = true; }
}
