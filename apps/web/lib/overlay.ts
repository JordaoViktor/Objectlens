export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type NormalizedPoint = [number, number];

/**
 * Compute the displayed video content rectangle for `object-fit: contain`
 * inside a container of `containerWidth` x `containerHeight` CSS pixels.
 */
export function computeContentRect(
  contentWidth: number,
  contentHeight: number,
  containerWidth: number,
  containerHeight: number,
): Rect {
  if (contentWidth <= 0 || contentHeight <= 0 || containerWidth <= 0 || containerHeight <= 0) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  const scale = Math.min(containerWidth / contentWidth, containerHeight / contentHeight);
  const width = contentWidth * scale;
  const height = contentHeight * scale;
  return {
    x: (containerWidth - width) / 2,
    y: (containerHeight - height) / 2,
    width,
    height,
  };
}

/** Map a normalized bbox to canvas CSS pixels, optionally mirroring x once. */
export function normalizedBoxToRect(
  bbox: [number, number, number, number],
  rect: Rect,
  mirrored: boolean,
): Rect {
  const [x1, y1, x2, y2] = bbox;
  const left = mirrored ? 1 - x2 : x1;
  const right = mirrored ? 1 - x1 : x2;
  const clampedLeft = Math.max(0, Math.min(1, left));
  const clampedRight = Math.max(0, Math.min(1, right));
  const clampedTop = Math.max(0, Math.min(1, y1));
  const clampedBottom = Math.max(0, Math.min(1, y2));
  return {
    x: rect.x + clampedLeft * rect.width,
    y: rect.y + clampedTop * rect.height,
    width: (clampedRight - clampedLeft) * rect.width,
    height: (clampedBottom - clampedTop) * rect.height,
  };
}

/** Map a normalized point to canvas CSS pixels, optionally mirroring x once. */
export function normalizedPointToCanvas(
  point: NormalizedPoint,
  rect: Rect,
  mirrored: boolean,
): [number, number] {
  const [nx, ny] = point;
  const x = mirrored ? 1 - nx : nx;
  return [rect.x + x * rect.width, rect.y + ny * rect.height];
}

/** Invert display mapping for pointer events; returns normalized coords or null outside content. */
export function pointerToNormalized(
  clientX: number,
  clientY: number,
  canvasRect: { left: number; top: number; width: number; height: number },
  contentRect: Rect,
  mirrored: boolean,
): NormalizedPoint | null {
  if (
    clientX < canvasRect.left + contentRect.x ||
    clientX > canvasRect.left + contentRect.x + contentRect.width ||
    clientY < canvasRect.top + contentRect.y ||
    clientY > canvasRect.top + contentRect.y + contentRect.height
  ) {
    return null;
  }
  const localX = (clientX - canvasRect.left - contentRect.x) / contentRect.width;
  const localY = (clientY - canvasRect.top - contentRect.y) / contentRect.height;
  const unmappedX = mirrored ? 1 - localX : localX;
  return [Math.max(0, Math.min(1, unmappedX)), Math.max(0, Math.min(1, localY))];
}

/** Pose landmark connections (MediaPipe Pose 33 landmarks). */
export const POSE_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10], [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19],
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20],
  [11, 23], [12, 24], [23, 24], [23, 25], [24, 26], [25, 27], [26, 28],
  [27, 29], [28, 30], [29, 31], [30, 32], [27, 31], [28, 32],
];

export const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];
