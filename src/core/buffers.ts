/** Aligned size (ceil to 256 bytes — WebGPU uniform buffer offset alignment) */
export function alignedSize(size: number, alignment = 256): number {
  return Math.ceil(size / alignment) * alignment;
}

export function createStorageBuffer(
  device: GPUDevice,
  byteSize: number,
  label?: string,
): GPUBuffer {
  return device.createBuffer({
    label,
    size: byteSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
}

export function createUniformBuffer(
  device: GPUDevice,
  byteSize: number,
  label?: string,
): GPUBuffer {
  return device.createBuffer({
    label,
    size: alignedSize(byteSize, 256),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
}

export function createReadbackBuffer(
  device: GPUDevice,
  byteSize: number,
  label?: string,
): GPUBuffer {
  return device.createBuffer({
    label,
    size: byteSize,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
}

/** Upload a Float32Array or Uint32Array to a GPU buffer immediately. */
export function writeBuffer(
  device: GPUDevice,
  buffer: GPUBuffer,
  data: Float32Array | Uint32Array,
  offset = 0,
) {
  device.queue.writeBuffer(buffer, offset, data.buffer, data.byteOffset, data.byteLength);
}

/** Create a small uniform buffer pre-filled with data. */
export function createFilledUniform(
  device: GPUDevice,
  data: Float32Array | Uint32Array,
  label?: string,
): GPUBuffer {
  const buf = createUniformBuffer(device, data.byteLength, label);
  writeBuffer(device, buf, data);
  return buf;
}
