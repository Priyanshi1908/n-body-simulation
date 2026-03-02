export interface GPUContext {
  adapter: GPUAdapter;
  device: GPUDevice;
  canvasFormat: GPUTextureFormat;
  hasTimestamps: boolean;
  hasF16: boolean;
  limits: {
    maxWorkgroupSizeX: number;
    maxStorageBufferBindingSize: number;
  };
}

export async function initWebGPU(canvas: HTMLCanvasElement): Promise<{
  ctx: GPUCanvasContext;
  gpu: GPUContext;
}> {
  if (!navigator.gpu) {
    throw new Error('WebGPU not supported in this browser.');
  }

  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (!adapter) throw new Error('No suitable GPU adapter found.');

  const hasTimestamps = adapter.features.has('timestamp-query');
  const hasF16 = adapter.features.has('shader-f16');

  const requiredFeatures: GPUFeatureName[] = [];
  if (hasTimestamps) requiredFeatures.push('timestamp-query');
  if (hasF16) requiredFeatures.push('shader-f16');

  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });

  device.lost.then((info) => {
    console.error('GPU device lost:', info.message, info.reason);
    if (info.reason !== 'destroyed') window.location.reload();
  });

  const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  const ctx = canvas.getContext('webgpu') as GPUCanvasContext;
  ctx.configure({
    device,
    format: canvasFormat,
    alphaMode: 'premultiplied',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });

  return {
    ctx,
    gpu: {
      adapter,
      device,
      canvasFormat,
      hasTimestamps,
      hasF16,
      limits: {
        maxWorkgroupSizeX: device.limits.maxComputeWorkgroupSizeX,
        maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      },
    },
  };
}

export function createShaderModule(device: GPUDevice, code: string, label?: string): GPUShaderModule {
  const module = device.createShaderModule({ code, label });
  // Check for compilation errors (async, non-blocking)
  module.getCompilationInfo().then((info) => {
    for (const msg of info.messages) {
      if (msg.type === 'error') {
        console.error(`[WGSL ${label ?? ''}] ${msg.message} at line ${msg.lineNum}:${msg.linePos}`);
      } else if (msg.type === 'warning') {
        console.warn(`[WGSL ${label ?? ''}] ${msg.message}`);
      }
    }
  });
  return module;
}
