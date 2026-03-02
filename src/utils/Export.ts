/** Screenshot: download the canvas as PNG */
export function downloadScreenshot(canvas: HTMLCanvasElement, filename = 'nbody.png') {
  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a   = document.createElement('a');
    a.href     = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }, 'image/png');
}
