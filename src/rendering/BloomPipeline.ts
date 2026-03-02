import { createShaderModule } from '../core/device.ts';
import { createUniformBuffer, writeBuffer } from '../core/buffers.ts';
import bloomDownWGSL from './shaders/bloom_downsample.wgsl?raw';
import bloomUpWGSL   from './shaders/bloom_upsample.wgsl?raw';

const BLOOM_LEVELS = 5;

export class BloomPipeline {
  private device: GPUDevice;
  private sampler: GPUSampler;

  // Render textures at each mip level
  private levels: GPUTexture[] = [];
  private levelViews: GPUTextureView[] = [];

  // Pipelines
  private thresholdPipeline!: GPURenderPipeline;
  private downsamplePipeline!: GPURenderPipeline;
  private upsamplePipeline!: GPURenderPipeline;

  // Uniform buffers (one per level for texel_size)
  private downParams: GPUBuffer[] = [];
  private upParams:   GPUBuffer[] = [];

  // Bind group layouts
  private downBGL!: GPUBindGroupLayout;
  private upBGL!:   GPUBindGroupLayout;

  // Cached bind groups (rebuilt on resize, not per-frame)
  private _downBGs: GPUBindGroup[] = [];
  private _upBGs:   GPUBindGroup[] = [];

  private levels_ = BLOOM_LEVELS;

  /** Output: the fully composed bloom texture (level 0 after upsample) */
  get outputView(): GPUTextureView { return this.levelViews[0]; }

  constructor(device: GPUDevice) {
    this.device = device;
    this.sampler = device.createSampler({
      magFilter: 'linear', minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this._buildPipelines();
  }

  private _buildPipelines() {
    const { device } = this;
    const downMod = createShaderModule(device, bloomDownWGSL, 'bloom_down');
    const upMod   = createShaderModule(device, bloomUpWGSL,   'bloom_up');

    this.downBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });
    this.upBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    const fragTargets: GPUColorTargetState[] = [{ format: 'rgba16float' }];
    const primState: GPUPrimitiveState = { topology: 'triangle-list' };

    const makeRP = (mod: GPUShaderModule, entry: string, bgl: GPUBindGroupLayout): GPURenderPipeline =>
      device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        vertex:   { module: mod, entryPoint: 'vs_main' },
        fragment: { module: mod, entryPoint: entry, targets: fragTargets },
        primitive: primState,
      });

    this.thresholdPipeline  = makeRP(downMod, 'fs_threshold',  this.downBGL);
    this.downsamplePipeline = makeRP(downMod, 'fs_downsample', this.downBGL);
    this.upsamplePipeline   = makeRP(upMod,   'fs_upsample',   this.upBGL);
  }

  resize(width: number, height: number, numLevels = BLOOM_LEVELS, hdrView: GPUTextureView) {
    // Destroy old textures
    this.levels.forEach(t => t.destroy());
    this.levels     = [];
    this.levelViews = [];
    this.downParams.forEach(b => b.destroy());
    this.upParams.forEach(b => b.destroy());
    this.downParams = [];
    this.upParams   = [];

    this.levels_ = numLevels;

    let w = width, h = height;
    for (let i = 0; i < numLevels; i++) {
      w = Math.max(1, Math.floor(w / (i === 0 ? 1 : 2)));
      h = Math.max(1, Math.floor(h / (i === 0 ? 1 : 2)));
      const tex = this.device.createTexture({
        label: `bloom_level_${i}`,
        size: [w, h, 1],
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.levels.push(tex);
      this.levelViews.push(tex.createView());

      // Downsample param: texel_size of SOURCE texture
      const srcW = i === 0 ? width  : Math.max(1, Math.floor(width  / Math.pow(2, i - 1)));
      const srcH = i === 0 ? height : Math.max(1, Math.floor(height / Math.pow(2, i - 1)));
      const dp = createUniformBuffer(this.device, 16, `bloom_dp_${i}`);
      writeBuffer(this.device, dp, new Float32Array([1 / srcW, 1 / srcH, 0.9, 0.3]));
      this.downParams.push(dp);

      // Upsample param: texel_size of the current (smaller) level
      const up = createUniformBuffer(this.device, 16, `bloom_up_${i}`);
      writeBuffer(this.device, up, new Float32Array([1 / w, 1 / h, 0.5, 0]));
      this.upParams.push(up);
    }

    // Pre-create all bind groups — eliminates 9-10 createBindGroup calls per frame
    this._downBGs = [];
    this._upBGs   = [];
    for (let i = 0; i < numLevels; i++) {
      const srcView = i === 0 ? hdrView : this.levelViews[i - 1];
      this._downBGs.push(this._makeBG(this.downBGL, this.downParams[i], srcView));
      this._upBGs.push(this._makeBG(this.upBGL, this.upParams[i], this.levelViews[i]));
    }
  }

  private _makeBG(bgl: GPUBindGroupLayout, paramBuf: GPUBuffer, srcView: GPUTextureView): GPUBindGroup {
    return this.device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: paramBuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: srcView },
      ],
    });
  }

  encode(encoder: GPUCommandEncoder) {
    const levels = this.levels_;

    // ── Pass 0: Threshold → level[0] ──
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: this.levelViews[0], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
      });
      pass.setPipeline(this.thresholdPipeline);
      pass.setBindGroup(0, this._downBGs[0]);
      pass.draw(3);
      pass.end();
    }

    // ── Downsample ──
    for (let i = 1; i < levels; i++) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: this.levelViews[i], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
      });
      pass.setPipeline(this.downsamplePipeline);
      pass.setBindGroup(0, this._downBGs[i]);
      pass.draw(3);
      pass.end();
    }

    // ── Upsample (additive blend back up) ──
    for (let i = levels - 1; i > 0; i--) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: this.levelViews[i - 1],
          loadOp: 'load',  // keep existing content from downsample
          storeOp: 'store',
        }],
      });
      pass.setPipeline(this.upsamplePipeline);
      pass.setBindGroup(0, this._upBGs[i]);
      pass.draw(3);
      pass.end();
    }
  }
}
