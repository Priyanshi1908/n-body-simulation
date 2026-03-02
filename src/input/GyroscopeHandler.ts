import { Camera } from '../rendering/Camera.ts';

export class GyroscopeHandler {
  private enabled = false;
  private camera: Camera;
  private listener: ((e: DeviceOrientationEvent) => void) | null = null;

  constructor(camera: Camera) {
    this.camera = camera;
  }

  async enable(): Promise<boolean> {
    // iOS 13+ requires permission
    if (typeof (DeviceOrientationEvent as unknown as { requestPermission?: () => Promise<string> }).requestPermission === 'function') {
      try {
        const perm = await (DeviceOrientationEvent as unknown as { requestPermission: () => Promise<string> }).requestPermission();
        if (perm !== 'granted') return false;
      } catch {
        return false;
      }
    }

    this.listener = (e: DeviceOrientationEvent) => {
      if (e.alpha === null || e.beta === null || e.gamma === null) return;
      this.camera.setGyro(e.alpha, e.beta, e.gamma ?? 0);
      this.camera.autoOrbit = false;
    };
    window.addEventListener('deviceorientation', this.listener);
    this.enabled = true;
    return true;
  }

  disable() {
    if (this.listener) window.removeEventListener('deviceorientation', this.listener);
    this.camera.disableGyro();
    this.enabled = false;
  }

  get isEnabled() { return this.enabled; }
}
