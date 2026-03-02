import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    port: 3000,
    headers: {
      // Required for SharedArrayBuffer (used by some WebGPU operations)
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  build: {
    target: 'esnext',
    rollupOptions: {
      output: {
        manualChunks: {
          core: ['./src/core/device.ts', './src/core/buffers.ts'],
        },
      },
    },
  },
  // Ensure .wgsl files are treated as raw strings via ?raw suffix
  assetsInclude: ['**/*.wgsl'],
});
