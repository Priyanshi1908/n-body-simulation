import { Camera } from '../rendering/Camera.ts';

export class MouseHandler {
  private dragging = false;
  private lastX    = 0;
  private lastY    = 0;

  constructor(canvas: HTMLElement, camera: Camera) {
    canvas.addEventListener('mousedown', (e) => {
      this.dragging = true;
      this.lastX    = e.clientX;
      this.lastY    = e.clientY;
      camera.autoOrbit = false;
    });

    window.addEventListener('mousemove', (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      camera.drag(dx, dy);
    });

    window.addEventListener('mouseup', () => { this.dragging = false; });

    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      camera.scroll(e.deltaY);
    }, { passive: false });
  }
}
