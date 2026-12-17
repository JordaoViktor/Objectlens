import { z } from "zod";

export const userSchema = z.object({
  id: z.string(),
  email: z.string(),
  display_name: z.string().nullable().optional(),
});

export const loginResponseSchema = z.object({
  user: userSchema,
  csrf_token: z.string(),
  expires_at: z.string(),
});

export const sessionConfigSchema = z.object({
  confidence: z.number().min(0).max(1),
  iou: z.number().min(0).max(1),
  classes: z.array(z.number().int().nonnegative()).nullable().optional(),
  max_detections: z.number().int().positive(),
  input_size: z.number().int().positive(),
  mode: z.enum(["detect", "pose", "hands", "pose+hands"]),
  tracker: z.object({
    high_threshold: z.number(),
    low_threshold: z.number(),
    new_track_threshold: z.number(),
    match_threshold: z.number(),
    track_buffer: z.number().int(),
  }),
  zones: z.object({
    anchor: z.enum(["bottom_center", "center"]),
    hysteresis_frames: z.number().int(),
    cooldown_ms: z.number().int(),
    min_track_age: z.number().int(),
    emit_initial_entry: z.boolean(),
    dwell_event_threshold_ms: z.number().int(),
    track_timeout_ms: z.number().int(),
  }),
  mirror: z.boolean(),
  orientation: z.number().int(),
  target_fps: z.number().positive(),
});

export type SessionConfig = z.infer<typeof sessionConfigSchema>;

export const sessionSchema = z.object({
  id: z.string(),
  name: z.string(),
  source_type: z.string(),
  transport: z.string(),
  mode: z.string(),
  status: z.string(),
  model_id: z.string(),
  runtime: z.string().nullable().optional(),
  device: z.string().nullable().optional(),
  config_revision: z.number().int(),
  track_epoch: z.number().int(),
  created_at: z.string(),
  started_at: z.string().nullable().optional(),
  ended_at: z.string().nullable().optional(),
  last_error: z.string().nullable().optional(),
  config: sessionConfigSchema.nullable().optional(),
  live: z
    .object({
      active: z.boolean(),
      actual_runtime: z.string(),
      actual_device: z.string(),
      track_epoch: z.number().int(),
      dropped_frames: z.number().int(),
      queue_depth: z.number().int(),
      connections: z.number().int(),
    })
    .nullable()
    .optional(),
});

export type Session = z.infer<typeof sessionSchema>;

export const sessionListSchema = z.object({
  items: z.array(sessionSchema),
  total: z.number().int(),
  limit: z.number().int(),
  offset: z.number().int(),
});

export const zoneSchema = z.object({
  id: z.string(),
  zone_key: z.string(),
  session_id: z.string(),
  revision: z.number().int(),
  kind: z.enum(["zone", "tripwire"]),
  name: z.string(),
  points: z.array(z.array(z.number())),
  direction: z.enum(["both", "neg_to_pos", "pos_to_neg"]),
  active: z.boolean(),
  min_confidence: z.number(),
  created_at: z.string().nullable().optional(),
});

export type Zone = z.infer<typeof zoneSchema>;

export const zoneListSchema = z.object({ items: z.array(zoneSchema) });

export const eventSchema = z.object({
  id: z.string(),
  session_id: z.string(),
  epoch: z.number().int(),
  track_id: z.string(),
  event_key: z.string(),
  sequence: z.number().int(),
  event_type: z.string(),
  class_id: z.number().int(),
  label: z.string(),
  confidence: z.number(),
  timestamp_ms: z.number().int(),
  zone_key: z.string().nullable().optional(),
  zone_revision: z.number().int().nullable().optional(),
  dwell_ms: z.number().int().nullable().optional(),
  direction: z.string().nullable().optional(),
  reason: z.string().nullable().optional(),
  payload: z.record(z.string(), z.unknown()).optional(),
  created_at: z.string(),
});

export type SessionEvent = z.infer<typeof eventSchema>;

export const eventListSchema = z.object({
  items: z.array(eventSchema),
  total: z.number().int(),
  limit: z.number().int(),
  offset: z.number().int(),
});

export const analyticsSchema = z.object({
  session_id: z.string(),
  since: z.string(),
  until: z.string(),
  bucket_seconds: z.number().int(),
  timeline: z.array(
    z.object({
      bucket_start: z.string(),
      frames_processed: z.number().int(),
      frames_dropped: z.number().int(),
      detections: z.number().int(),
      max_active_tracks: z.number().int(),
      unique_tracks: z.number().int(),
      samples: z.number().int(),
      events: z.number().int(),
      avg_inference_ms: z.number().nullable(),
      avg_processing_ms: z.number().nullable(),
      inference_ms_sum: z.number(),
      processing_ms_sum: z.number(),
    }),
  ),
  events_by_type: z.record(z.string(), z.number()),
  events_by_label: z.record(z.string(), z.number()),
  events_by_zone: z.record(z.string(), z.number()),
  totals: z.object({
    frames_processed: z.number().int(),
    samples: z.number().int(),
    avg_inference_ms: z.number().nullable(),
    avg_processing_ms: z.number().nullable(),
    events: z.number().int(),
  }),
});

export type Analytics = z.infer<typeof analyticsSchema>;

export const videoSchema = z.object({
  id: z.string(),
  status: z.string(),
  content_type: z.string(),
  size_bytes: z.number().int(),
  checksum_sha256: z.string(),
  duration_seconds: z.number().nullable(),
  width: z.number().int().nullable(),
  height: z.number().int().nullable(),
  fps: z.number().nullable(),
  retention_deadline: z.string().nullable(),
  created_at: z.string().nullable(),
});

export type Video = z.infer<typeof videoSchema>;

export const jobSchema = z.object({
  id: z.string(),
  video_id: z.string(),
  session_id: z.string().nullable().optional(),
  status: z.string(),
  attempt: z.number().int(),
  progress: z.number(),
  version: z.number().int(),
  cancel_requested: z.boolean(),
  error_code: z.string().nullable().optional(),
  error_message: z.string().nullable().optional(),
  config: z.object({
    model_id: z.unknown().optional(),
    runtime: z.unknown().optional(),
    mode: z.unknown().optional(),
    annotated_export: z.unknown().optional(),
    sampling_fps: z.unknown().optional(),
  }),
  started_at: z.string().nullable().optional(),
  finished_at: z.string().nullable().optional(),
  created_at: z.string().nullable().optional(),
  updated_at: z.string().nullable().optional(),
});

export type AnalysisJob = z.infer<typeof jobSchema>;

export const artifactSchema = z.object({
  id: z.string(),
  job_id: z.string().nullable().optional(),
  video_id: z.string().nullable().optional(),
  kind: z.string(),
  format: z.string(),
  size_bytes: z.number().int(),
  checksum_sha256: z.string(),
  expires_at: z.string().nullable().optional(),
  metadata: z.record(z.string(), z.unknown()).optional(),
  created_at: z.string().nullable().optional(),
  download_url: z.string(),
});

export type Artifact = z.infer<typeof artifactSchema>;

export const benchmarkSchema = z.object({
  id: z.string(),
  status: z.string(),
  model_id: z.string(),
  runtime: z.string(),
  device: z.string(),
  config: z.record(z.string(), z.unknown()),
  fixture_hash: z.string(),
  environment: z.record(z.string(), z.unknown()),
  metrics: z.record(z.string(), z.unknown()),
  error_message: z.string().nullable().optional(),
  created_at: z.string(),
  started_at: z.string().nullable().optional(),
  finished_at: z.string().nullable().optional(),
});

export type BenchmarkRun = z.infer<typeof benchmarkSchema>;

export const benchmarkListSchema = z.object({
  items: z.array(benchmarkSchema),
  total: z.number().int(),
  limit: z.number().int(),
  offset: z.number().int(),
});

export const capabilitiesSchema = z.object({
  models: z.array(
    z.object({
      id: z.string(),
      display_name: z.string(),
      family: z.string(),
      task: z.string(),
      status: z.string(),
      input_size: z.number().int(),
      labels: z.array(z.string()),
      license: z.object({
        code: z.string(),
        weights: z.string(),
        source: z.string(),
        notes: z.string().nullable().optional(),
      }),
      runtimes: z.record(
        z.string(),
        z.object({
          filename: z.string(),
          exists: z.boolean(),
          verified: z.boolean(),
          url: z.string(),
          generated_by: z.string().nullable().optional(),
          device_support: z.array(z.string()),
        }),
      ),
      export: z.record(z.string(), z.unknown()).nullable().optional(),
      benchmark_status: z.string(),
    }),
  ),
  manifest_error: z.string().nullable().optional(),
  runtime: z.object({
    pytorch: z.object({
      available: z.boolean(),
      mps: z.boolean(),
      version: z.string().nullable(),
    }),
    onnxruntime_providers: z.array(z.string()),
    onnx_coreml_available: z.boolean(),
    inference_runtime: z.string(),
    inference_device: z.string(),
    demo_mode: z.boolean(),
  }),
  landmarks: z.object({
    mediapipe_installed: z.boolean(),
    assets: z.record(z.string(), z.boolean()),
    modes: z.array(z.string()),
  }),
  limits: z.record(z.string(), z.unknown()),
});

export type Capabilities = z.infer<typeof capabilitiesSchema>;

// WebSocket metadata contracts (v1)
const bboxSchema = z.tuple([z.number(), z.number(), z.number(), z.number()]);

export const detectionSchema = z.object({
  class_id: z.number().int().nonnegative(),
  label: z.string().max(200),
  confidence: z.number().min(0).max(1),
  bbox: bboxSchema,
  track_id: z.string().nullable(),
  track_age: z.number().int().optional(),
});

export const detectionsMessageSchema = z.object({
  v: z.literal(1),
  type: z.literal("detections"),
  session_id: z.string(),
  frame_id: z.number().int(),
  source_timestamp_ms: z.number().int(),
  source_width: z.number().int().positive(),
  source_height: z.number().int().positive(),
  model_id: z.string(),
  runtime: z.string(),
  device: z.string().optional(),
  track_epoch: z.number().int().optional(),
  inference_ms: z.number(),
  processing_ms: z.number(),
  detections: z.array(detectionSchema),
  metrics: z.object({
    processed_fps: z.number(),
    dropped_frames: z.number().int(),
    active_tracks: z.number().int().optional(),
    unique_tracks: z.number().int().optional(),
    class_counts: z.record(z.string(), z.number()).optional(),
    persistence_errors: z.number().int().optional(),
    echo: z.boolean().optional(),
  }),
  config: z
    .object({
      confidence: z.number(),
      classes: z.array(z.number()).nullable().optional(),
      mirror: z.boolean(),
      orientation: z.number(),
    })
    .optional(),
});

export const landmarkSchema = z.object({
  x: z.number(),
  y: z.number(),
  z: z.number().optional(),
  visibility: z.number().nullable().optional(),
  presence: z.number().nullable().optional(),
});

export const landmarksMessageSchema = z.object({
  v: z.literal(1),
  type: z.literal("landmarks"),
  session_id: z.string(),
  frame_id: z.number().int(),
  source_timestamp_ms: z.number().int(),
  sets: z.array(
    z.object({
      kind: z.enum(["pose", "hand"]),
      handedness: z.enum(["Left", "Right", "Unknown"]).nullable().optional(),
      score: z.number().nullable().optional(),
      label: z.string().nullable().optional(),
      landmarks: z.array(landmarkSchema),
    }),
  ),
  gestures: z.array(
    z.object({
      gesture: z.string(),
      handedness: z.string().nullable().optional(),
      confidence: z.number(),
    }),
  ),
  exercise: z
    .object({
      exercise: z.string(),
      reps: z.number().int(),
      left_reps: z.number().int(),
      right_reps: z.number().int(),
      experimental: z.boolean().optional(),
    })
    .nullable()
    .optional(),
});

export const zoneEventMessageSchema = z.object({
  v: z.literal(1),
  type: z.literal("zone_event"),
  session_id: z.string(),
  frame_id: z.number().int(),
  source_timestamp_ms: z.number().int(),
  event: z.object({
    event_key: z.string(),
    event_type: z.string(),
    zone_key: z.string(),
    zone_revision: z.number().int(),
    zone_kind: z.string(),
    track_id: z.string(),
    class_id: z.number().int(),
    label: z.string(),
    confidence: z.number(),
    timestamp_ms: z.number().int(),
    dwell_ms: z.number().int().nullable().optional(),
    direction: z.string().nullable().optional(),
    reason: z.string().nullable().optional(),
    sequence: z.number().int().optional(),
    payload: z.record(z.string(), z.unknown()).optional(),
  }),
});

export const sessionStateMessageSchema = z.object({
  v: z.literal(1),
  type: z.literal("session_state"),
  session_id: z.string(),
  status: z.string(),
  track_epoch: z.number().int().optional(),
  model_id: z.string().optional(),
  runtime: z.string().optional(),
  device: z.string().optional(),
  mode: z.string().optional(),
  config_revision: z.number().int().optional(),
});

export const errorMessageSchema = z.object({
  v: z.literal(1),
  type: z.literal("error"),
  code: z.string(),
  message: z.string(),
  frame_id: z.number().int().optional(),
  reason: z.string().optional(),
  recoverable: z.boolean().optional(),
});

export const heartbeatMessageSchema = z.object({
  v: z.literal(1),
  type: z.literal("heartbeat"),
  session_id: z.string(),
  status: z.string().optional(),
  track_epoch: z.number().int().optional(),
  server_time: z.string().optional(),
});

export const configAckMessageSchema = z.object({
  v: z.literal(1),
  type: z.literal("config_ack"),
  session_id: z.string(),
  config_revision: z.number().int(),
  track_epoch: z.number().int().optional(),
  config: z.record(z.string(), z.unknown()).optional(),
});

export const wsMessageSchema = z.discriminatedUnion("type", [
  detectionsMessageSchema,
  landmarksMessageSchema,
  zoneEventMessageSchema,
  sessionStateMessageSchema,
  errorMessageSchema,
  heartbeatMessageSchema,
  configAckMessageSchema,
]);

export type WsMessage = z.infer<typeof wsMessageSchema>;
export type DetectionMessage = z.infer<typeof detectionsMessageSchema>;
export type LandmarksMessage = z.infer<typeof landmarksMessageSchema>;
export type ZoneEventMessage = z.infer<typeof zoneEventMessageSchema>;
export type Landmark = z.infer<typeof landmarkSchema>;
