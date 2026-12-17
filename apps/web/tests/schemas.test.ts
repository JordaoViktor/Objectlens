import { describe, expect, it } from "vitest";
import { wsMessageSchema } from "@/lib/schemas";

describe("websocket metadata contracts", () => {
  it("validates a detections message", () => {
    const message = {
      v: 1,
      type: "detections",
      session_id: "00000000-0000-0000-0000-000000000001",
      frame_id: 12,
      source_timestamp_ms: 4133,
      source_width: 1280,
      source_height: 720,
      model_id: "yolo11n",
      runtime: "pytorch-mps",
      inference_ms: 9.4,
      processing_ms: 12.1,
      detections: [
        {
          class_id: 0,
          label: "person",
          confidence: 0.91,
          bbox: [0.12, 0.2, 0.48, 0.85],
          track_id: "12",
        },
      ],
      metrics: { processed_fps: 8.1, dropped_frames: 2 },
    };
    const parsed = wsMessageSchema.safeParse(message);
    expect(parsed.success).toBe(true);
  });

  it("rejects invalid bbox coordinates and unknown message types", () => {
    const invalid = {
      v: 1,
      type: "detections",
      session_id: "s",
      frame_id: 1,
      source_timestamp_ms: 0,
      source_width: 10,
      source_height: 10,
      model_id: "m",
      runtime: "r",
      inference_ms: 1,
      processing_ms: 1,
      detections: [
        { class_id: 0, label: "person", confidence: 1.5, bbox: [0, 0, 1, 1], track_id: null },
      ],
      metrics: { processed_fps: 1, dropped_frames: 0 },
    };
    expect(wsMessageSchema.safeParse(invalid).success).toBe(false);
    expect(wsMessageSchema.safeParse({ v: 1, type: "execute", cmd: "rm -rf /" }).success).toBe(false);
    expect(wsMessageSchema.safeParse({ type: "detections" }).success).toBe(false);
  });

  it("validates zone events, hearts and version mismatch", () => {
    const zoneEvent = {
      v: 1,
      type: "zone_event",
      session_id: "s",
      frame_id: 1,
      source_timestamp_ms: 100,
      event: {
        event_key: "k",
        event_type: "line_cross",
        zone_key: "z",
        zone_revision: 1,
        zone_kind: "tripwire",
        track_id: "3",
        class_id: 0,
        label: "person",
        confidence: 0.9,
        timestamp_ms: 100,
        direction: "neg_to_pos",
      },
    };
    expect(wsMessageSchema.safeParse(zoneEvent).success).toBe(true);
    expect(wsMessageSchema.safeParse({ ...zoneEvent, v: 2 }).success).toBe(false);
    expect(
      wsMessageSchema.safeParse({
        v: 1,
        type: "heartbeat",
        session_id: "s",
        status: "ACTIVE",
      }).success,
    ).toBe(true);
  });
});
