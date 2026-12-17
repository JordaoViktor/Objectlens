export const FRAME_PROTOCOL_VERSION = 1;
export const FRAME_HEADER_SIZE = 13;

export function packFramePacket(frameId: number, timestampMs: number, jpeg: ArrayBuffer): ArrayBuffer {
  if (!Number.isInteger(frameId) || frameId < 0 || frameId > 0xffffffff) {
    throw new Error("frameId must be a uint32");
  }
  if (!Number.isFinite(timestampMs) || timestampMs < 0) {
    throw new Error("timestampMs must be a non-negative finite number");
  }
  const buffer = new ArrayBuffer(FRAME_HEADER_SIZE + jpeg.byteLength);
  const view = new DataView(buffer);
  view.setUint8(0, FRAME_PROTOCOL_VERSION);
  view.setUint32(1, frameId, false);
  view.setBigUint64(5, BigInt(Math.floor(timestampMs)), false);
  new Uint8Array(buffer, FRAME_HEADER_SIZE).set(new Uint8Array(jpeg));
  return buffer;
}

export function fitCaptureSize(
  sourceWidth: number,
  sourceHeight: number,
  targetHeight: number,
  maxWidth: number,
  maxHeight: number,
): { width: number; height: number } {
  if (sourceWidth <= 0 || sourceHeight <= 0) return { width: 640, height: 360 };
  const scaleByHeight = targetHeight / sourceHeight;
  let width = Math.round(sourceWidth * scaleByHeight);
  let height = Math.round(sourceHeight * scaleByHeight);
  const maxScale = Math.min(maxWidth / width, maxHeight / height, 1);
  width = Math.max(2, Math.round(width * maxScale));
  height = Math.max(2, Math.round(height * maxScale));
  // JPEG encoders prefer even dimensions.
  if (width % 2 !== 0) width -= 1;
  if (height % 2 !== 0) height -= 1;
  return { width: Math.max(2, width), height: Math.max(2, height) };
}
