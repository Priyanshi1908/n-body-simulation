/// <reference types="vite/client" />

// WGSL shader imports via ?raw suffix
declare module '*.wgsl?raw' {
  const src: string;
  export default src;
}
