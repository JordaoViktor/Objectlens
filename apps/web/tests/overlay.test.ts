import { describe, expect, it } from "vitest";
import {
  computeContentRect,
  normalizedBoxToRect,
  normalizedPointToCanvas,
  pointerToNormalized,
} from "@/lib/overlay";
import { fitCaptureSize, packFramePacket, FRAME_HEADER_SIZE } from "@/lib/frame-protocol";

describe("overlay geometry", () => {
  it("computes letterboxed content rect for object-fit contain", () => {
    const rect = computeContentRect(1920, 1080, 800, 800);
    expect(rect.width).toBeCloseTo(800);
    expect(rect.height).toBeCloseTo(450);
    expect(rect.x).toBeCloseTo(0);
    expect(rect.y).toBeCloseTo(175);
  });

  it("handles portrait content in landscape container", () => {
    const rect = computeContentRect(720, 1280, 1280, 720);
    expect(rect.height).toBeCloseTo(720);
    expect(rect.width).toBeCloseTo(405);
    expect(rect.x).toBeCloseTo((1280 - 405) / 2);
    expect(rect.y).toBeCloseTo(0);
  });

  it("maps normalized box to pixels and mirrors x exactly once", () => {
    const rect = { x: 100, y: 50, width: 400, height: 200 };
    const normal = normalizedBoxToRect([0.1, 0.2, 0.4, 0.6], rect, false);
    expect(normal.x).toBeCloseTo(140);
    expect(normal.y).toBeCloseTo(90);
    expect(normal.width).toBeCloseTo(120);
    expect(normal.height).toBeCloseTo(80);
    const mirrored = normalizedBoxToRect([0.1, 0.2, 0.4, 0.6], rect, true);
    expect(mirrored.x).toBeCloseTo(100 + (1 - 0.4) * 400);
    expect(mirrored.width).toBeCloseTo(120);
    expect(mirrored.y).toBeCloseTo(90);
  });

  it("maps normalized points with mirror", () => {
    const rect = { x: 0, y: 0, width: 100, height: 50 };
    expect(normalizedPointToCanvas([0.25, 0.5], rect, false)).toEqual([25, 25]);
    expect(normalizedPointToCanvas([0.25, 0.5], rect, true)).toEqual([75, 25]);
  });

  it("inverts pointer mapping exactly and rejects black bars", () => {
    const canvasRect = { left: 10, top: 20, width: 800, height: 600 };
    const contentRect = computeContentRect(1920, 1080, 800, 600);
    const inside = pointerToNormalized(
      canvasRect.left + contentRect.x + contentRect.width * 0.25,
      canvasRect.top + contentRect.y + contentRect.height * 0.5,
      canvasRect,
      contentRect,
      false,
    );
    expect(inside?.[0]).toBeCloseTo(0.25);
    expect(inside?.[1]).toBeCloseTo(0.5);
    const mirrored = pointerToNormalized(
      canvasRect.left + contentRect.x + contentRect.width * 0.25,
      canvasRect.top + contentRect.y + contentRect.height * 0.5,
      canvasRect,
      contentRect,
      true,
    );
    expect(mirrored?.[0]).toBeCloseTo(0.75);
    // top letterbox black bar
    const outside = pointerToNormalized(
      canvasRect.left + 400,
      canvasRect.top + contentRect.y / 2,
      canvasRect,
      contentRect,
      false,
    );
    expect(outside).toBeNull();
  });
});

describe("frame protocol", () => {
  it("packs a versioned network-byte-order header", () => {
    const jpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xd9]).buffer;
    const packet = packFramePacket(0x01020304, 123456, jpeg);
    expect(packet.byteLength).toBe(FRAME_HEADER_SIZE + 4);
    const view = new DataView(packet);
    expect(view.getUint8(0)).toBe(1);
    expect(view.getUint32(1, false)).toBe(0x01020304);
    expect(view.getBigUint64(5, false)).toBe(BigInt(123456));
    expect(new Uint8Array(packet, FRAME_HEADER_SIZE)).toEqual(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]));
  });

  it("rejects out-of-range sequence ids", () => {
    expect(() => packFramePacket(-1, 0, new ArrayBuffer(0))).toThrow();
    expect(() => packFramePacket(2 ** 32, 0, new ArrayBuffer(0))).toThrow();
  });

  it("fits capture size inside server limits preserving aspect ratio", () => {
    const landscape = fitCaptureSize(1920, 1080, 720, 1920, 1080);
    expect(landscape.width).toBeLessThanOrEqual(1920);
    expect(landscape.height).toBeLessThanOrEqual(1080);
    expect(landscape.height).toBe(720);
    expect(landscape.width).toBe(1280);
    const portrait = fitCaptureSize(720, 1280, 1080, 1920, 1080);
    expect(portrait.height).toBe(1080);
    expect(portrait.width).toBeLessThanOrEqual(1920);
    expect(portrait.width).toBe(608);
  });
});
