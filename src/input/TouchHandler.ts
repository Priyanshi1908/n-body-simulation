import { Camera } from '../rendering/Camera.ts';

export class TouchHandler {
  private lastTouches: Touch[] = [];
  private lastPinchDist = 0;

  constructor(canvas: HTMLElement, camera: Camera) {
    canvas.addEventListener('touchstart', (e) => {
      e.preventDefault();
      this.lastTouches = Array.from(e.touches);
      if (e.touches.length === 2) {
        this.lastPinchDist = this._dist(e.touches[0], e.touches[1]);
        camera.autoOrbit = false;
      }
      if (e.touches.length === 1) {
        camera.autoOrbit = false;
      }
    }, { passive: false });

    canvas.addEventListener('touchmove', (e) => {
      e.preventDefault();
      if (e.touches.length === 1 && this.lastTouches.length === 1) {
        const dx = e.touches[0].clientX - this.lastTouches[0].clientX;
        const dy = e.touches[0].clientY - this.lastTouches[0].clientY;
        camera.drag(dx, dy);
      }
      if (e.touches.length === 2 && this.lastTouches.length >= 2) {
        const newDist = this._dist(e.touches[0], e.touches[1]);
        const delta   = this.lastPinchDist - newDist;
        camera.scroll(delta * 2);
        this.lastPinchDist = newDist;
      }
      this.lastTouches = Array.from(e.touches);
    }, { passive: false });

    canvas.addEventListener('touchend', (e) => {
      this.lastTouches = Array.from(e.touches);
    }, { passive: false });
  }

  private _dist(a: Touch, b: Touch): number {
    const dx = a.clientX - b.clientX;
    const dy = a.clientY - b.clientY;
    return Math.sqrt(dx * dx + dy * dy);
  }
}
