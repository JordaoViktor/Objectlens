/**
 * Synthetic demo scene matching the deterministic color-blob FakeDetector.
 * Pure red => person (class 0), pure green => car (class 1), pure blue => bicycle (class 2).
 * Never presented as real recognition.
 */
export const SYNTHETIC_WIDTH = 640;
export const SYNTHETIC_HEIGHT = 360;

export function drawSyntheticScene(ctx: CanvasRenderingContext2D, frameIndex: number): void {
  const width = SYNTHETIC_WIDTH;
  const height = SYNTHETIC_HEIGHT;
  const t = ((frameIndex * 4) % 240) / 239;
  ctx.fillStyle = "rgb(32, 32, 32)";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "rgb(48, 48, 48)";
  ctx.lineWidth = 1;
  for (let x = 0; x < width; x += 80) {
    ctx.beginPath();
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, height);
    ctx.stroke();
  }
  for (let y = 0; y < height; y += 60) {
    ctx.beginPath();
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(width, y + 0.5);
    ctx.stroke();
  }
  // red person left -> right
  const px = Math.round((0.05 + 0.8 * t) * width);
  const py = Math.round(0.3 * height);
  ctx.fillStyle = "rgb(255, 0, 0)";
  ctx.fillRect(px, py, 56, 110);
  // green car right -> left
  const cx = Math.round((0.85 - 0.65 * t) * width);
  const cy = Math.round(0.68 * height);
  ctx.fillStyle = "rgb(0, 255, 0)";
  ctx.fillRect(cx, cy, 110, 54);
  // blue bicycle stationary
  const bx = Math.round(0.08 * width);
  const by = Math.round(0.72 * height);
  ctx.fillStyle = "rgb(0, 0, 255)";
  ctx.fillRect(bx, by, 42, 40);
  ctx.fillStyle = "rgba(255,255,255,0.75)";
  ctx.font = "600 12px ui-sans-serif, system-ui";
  ctx.fillText("SIMULATED DEMO SCENE · synthetic shapes · fake detector", 10, height - 12);
}
