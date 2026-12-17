"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Camera,
  CircleStop,
  Crosshair,
  Pause,
  Play,
  RefreshCw,
  ShieldAlert,
  Trash2,
  Video,
} from "lucide-react";
import { ApiError, apiFetch, apiJson, getCsrfToken, wsBaseUrl } from "@/lib/api";
import {
  capabilitiesSchema,
  sessionSchema,
  wsMessageSchema,
  zoneListSchema,
  type Capabilities,
  type LandmarksMessage,
  type Session,
  type Zone,
} from "@/lib/schemas";
import { fitCaptureSize, packFramePacket } from "@/lib/frame-protocol";
import type { NormalizedPoint } from "@/lib/overlay";
import {
  SYNTHETIC_HEIGHT,
  SYNTHETIC_WIDTH,
  drawSyntheticScene,
} from "@/components/camera/synthetic-scene";
import { VisionCanvas, type OverlayState } from "@/components/vision/vision-canvas";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Alert } from "@/components/ui/alert";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { shortId } from "@/lib/utils";

type SourceMode = "camera" | "demo";
type TransportMode = "ws" | "webrtc";
type LiveStatus = "idle" | "starting" | "active" | "paused" | "stopping" | "error" | "ended";

interface EventRow {
  id: string;
  event_type: string;
  label: string;
  track_id: string;
  zone_name: string;
  timestamp_ms: number;
  dwell_ms?: number | null;
  direction?: string | null;
  reason?: string | null;
  confidence: number;
}

interface LiveStats {
  inputFps: number;
  processedFps: number;
  inferenceMs: number | null;
  processingMs: number | null;
  e2eMs: number | null;
  droppedFrames: number;
  activeTracks: number;
  uniqueTracks: number;
  classCounts: Record<string, number>;
  runtime: string;
  device: string;
  modelId: string;
  trackEpoch: number;
  persistenceErrors: number;
  frameCount: number;
  exercise: LandmarksMessage["exercise"] | null;
  gestures: LandmarksMessage["gestures"];
}

interface MetricsAccumulator {
  processedFps: number;
  inferenceMs: number;
  processingMs: number;
  activeTracks: number;
  uniqueTracks: number;
  droppedFrames: number;
  classCounts: Record<string, number>;
  runtime: string;
  device: string;
  modelId: string;
  trackEpoch: number;
  persistenceErrors: number;
  frameCount: number;
  exercise: LandmarksMessage["exercise"] | null;
  gestures: LandmarksMessage["gestures"];
}

const EMPTY_ACCUMULATOR: MetricsAccumulator = {
  processedFps: 0,
  inferenceMs: 0,
  processingMs: 0,
  activeTracks: 0,
  uniqueTracks: 0,
  droppedFrames: 0,
  classCounts: {},
  runtime: "",
  device: "",
  modelId: "",
  trackEpoch: 1,
  persistenceErrors: 0,
  frameCount: 0,
  exercise: null,
  gestures: [],
};

function permissionErrorMessage(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === "NotAllowedError" || error.name === "SecurityError") {
      return "Camera permission was denied or blocked. Allow camera access in your browser settings and try again. A phone on LAN needs HTTPS.";
    }
    if (error.name === "NotFoundError" || error.name === "OverconstrainedError") {
      return "No compatible camera was found. Choose another device or use the simulated demo scene.";
    }
    if (error.name === "NotReadableError" || error.name === "AbortError") {
      return "The camera is busy or could not be started. Close other apps using it and retry.";
    }
  }
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return "Unexpected error";
}

export default function LivePage() {
  const capabilities = useQuery({
    queryKey: ["capabilities"],
    queryFn: async () => capabilitiesSchema.parse(await apiFetch("/api/v1/capabilities")),
  });
  const caps: Capabilities | undefined = capabilities.data;

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const demoCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<OverlayState>({
    width: 1280,
    height: 720,
    updatedAt: 0,
    detections: [],
    landmarks: [],
    gestures: [],
    exercise: null,
    zones: [],
    mirror: false,
    showZones: true,
    showLabels: true,
    draftPoints: [],
  });
  const streamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const pcRef = useRef<RTCPeerConnection | null>(null);
  const captureTimerRef = useRef<number | null>(null);
  const statsTimerRef = useRef<number | null>(null);
  const pingTimerRef = useRef<number | null>(null);
  const creditTimerRef = useRef<number | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const configPatchTimerRef = useRef<number | null>(null);
  const runningRef = useRef(false);
  const pausedRef = useRef(false);
  const stoppingRef = useRef(false);
  const fallbackRef = useRef(false);
  const sessionIdRef = useRef<string | null>(null);
  const configRevisionRef = useRef(1);
  const effectiveTransportRef = useRef<TransportMode>("ws");
  const frameSeqRef = useRef(0);
  const outstandingSeqRef = useRef<number | null>(null);
  const outstandingCaptureTsRef = useRef<number | null>(null);
  const encodingRef = useRef(false);
  const lastE2eRef = useRef<number | null>(null);
  const sentTimestampsRef = useRef<number[]>([]);
  const metricsAccRef = useRef<MetricsAccumulator>({ ...EMPTY_ACCUMULATOR });
  const binaryTransportRef = useRef(true);
  const reconnectAttemptsRef = useRef(0);
  const zoneNamesRef = useRef<Record<string, string>>({});
  const formRef = useRef({
    sourceMode: "camera" as SourceMode,
    transport: "ws" as TransportMode,
    mode: "detect",
    resolution: "720",
    mirror: true,
    targetFps: 8,
    maxWidth: 1920,
    maxHeight: 1080,
  });

  const [status, setStatus] = useState<LiveStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessionInfo, setSessionInfo] = useState<Session | null>(null);
  const [effectiveTransport, setEffectiveTransport] = useState<TransportMode>("ws");
  const [tracksSnapshot, setTracksSnapshot] = useState<
    Array<{ track_id: string; label: string; confidence: number; track_age: number }>
  >([]);

  const [sourceMode, setSourceMode] = useState<SourceMode>("camera");
  const [transport, setTransport] = useState<TransportMode>("ws");
  const [mode, setMode] = useState("detect");
  const [modelId, setModelId] = useState("yolo11s");
  const [runtime, setRuntime] = useState("auto");
  const [resolution, setResolution] = useState("1080");
  const [inferenceSize, setInferenceSize] = useState("960");
  const [facingMode, setFacingMode] = useState<"user" | "environment">("user");
  const [deviceId, setDeviceId] = useState("");
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [confidence, setConfidence] = useState(0.35);
  const [selectedClasses, setSelectedClasses] = useState<number[] | null>(null);
  const [mirror, setMirror] = useState(true);
  const [showZones, setShowZones] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [classSearch, setClassSearch] = useState("");

  const [liveStats, setLiveStats] = useState<LiveStats>({
    inputFps: 0,
    processedFps: 0,
    inferenceMs: null,
    processingMs: null,
    e2eMs: null,
    droppedFrames: 0,
    activeTracks: 0,
    uniqueTracks: 0,
    classCounts: {},
    runtime: "",
    device: "",
    modelId: "",
    trackEpoch: 1,
    persistenceErrors: 0,
    frameCount: 0,
    exercise: null,
    gestures: [],
  });
  const [recentEvents, setRecentEvents] = useState<EventRow[]>([]);
  const [zones, setZones] = useState<Zone[]>([]);
  const [editMode, setEditMode] = useState<"zone" | "tripwire" | null>(null);
  const [draftPoints, setDraftPoints] = useState<NormalizedPoint[]>([]);
  const [zoneError, setZoneError] = useState<string | null>(null);

  const activeModel = useMemo(
    () => caps?.models.find((entry) => entry.id === (sourceMode === "demo" ? "demo-synthetic" : modelId)),
    [caps, modelId, sourceMode],
  );
  const selectableModels = useMemo(
    () => (caps?.models ?? []).filter((entry) => entry.family !== "fake" || caps?.runtime.demo_mode),
    [caps],
  );
  const modes = useMemo(() => {
    const available = caps?.landmarks.modes ?? ["detect"];
    return ["detect", "pose", "hands", "pose+hands"].filter((m) => available.includes(m) || m === "detect");
  }, [caps]);
  const demoAvailable = Boolean(caps?.runtime.demo_mode);
  const isActive = status === "active" || status === "paused";
  const controlsLocked = status === "starting" || status === "active" || status === "paused" || status === "stopping";

  useEffect(() => {
    formRef.current = {
      sourceMode,
      transport,
      mode,
      resolution,
      mirror,
      targetFps: Number(caps?.limits.target_submit_fps ?? 8),
      maxWidth: Number(caps?.limits.max_frame_width ?? 1920),
      maxHeight: Number(caps?.limits.max_frame_height ?? 1080),
    };
  }, [sourceMode, transport, mode, resolution, mirror, caps]);

  useEffect(() => {
    overlayRef.current.mirror = mirror && sourceMode === "camera";
  }, [mirror, sourceMode]);
  useEffect(() => {
    overlayRef.current.showZones = showZones;
  }, [showZones]);
  useEffect(() => {
    overlayRef.current.showLabels = showLabels;
  }, [showLabels]);
  useEffect(() => {
    overlayRef.current.zones = zones;
  }, [zones]);
  useEffect(() => {
    overlayRef.current.draftPoints = draftPoints;
  }, [draftPoints]);
  useEffect(() => {
    // ONNX artifacts are exported with a fixed 640x640 input; keep the selector honest.
    if (runtime.startsWith("onnx") && inferenceSize !== "640") {
      setInferenceSize("640");
    }
  }, [runtime, inferenceSize]);

  const buildConfig = useCallback(
    (overrideMode?: string, overrideClasses?: number[] | null, overrideConfidence?: number) => {
      const effectiveMode = sourceMode === "demo" ? "detect" : overrideMode ?? mode;
      return {
        confidence: overrideConfidence ?? confidence,
        iou: 0.5,
        classes: overrideClasses === undefined ? selectedClasses : overrideClasses,
        max_detections: 100,
        input_size: runtime.startsWith("onnx") ? 640 : Number(inferenceSize),
        mode: effectiveMode,
        mirror,
        orientation: 0,
        target_fps: Number(caps?.limits.target_submit_fps ?? 8),
      };
    },
    [caps, confidence, inferenceSize, mirror, mode, runtime, selectedClasses, sourceMode],
  );

  const refreshZones = useCallback(async (sid: string) => {
    try {
      const data = zoneListSchema.parse(await apiFetch(`/api/v1/sessions/${sid}/zones`));
      const names: Record<string, string> = {};
      for (const zone of data.items) names[zone.zone_key] = zone.name;
      zoneNamesRef.current = names;
      setZones(data.items);
      overlayRef.current.zones = data.items;
    } catch {
      // non-fatal display issue
    }
  }, []);

  const clearTimers = useCallback(() => {
    for (const ref of [captureTimerRef, statsTimerRef, pingTimerRef, creditTimerRef, reconnectTimerRef]) {
      if (ref.current !== null) {
        window.clearTimeout(ref.current);
        window.clearInterval(ref.current);
        ref.current = null;
      }
    }
  }, []);

  const closeTransport = useCallback(() => {
    if (pcRef.current) {
      try {
        pcRef.current.onconnectionstatechange = null;
        pcRef.current.close();
      } catch {
        // ignore
      }
      pcRef.current = null;
    }
    if (wsRef.current) {
      const ws = wsRef.current;
      wsRef.current = null;
      ws.onopen = null;
      ws.onmessage = null;
      ws.onerror = null;
      ws.onclose = null;
      try {
        ws.close();
      } catch {
        // ignore
      }
    }
  }, []);

  const teardown = useCallback(
    async (options: { stopServer?: boolean; releaseCamera?: boolean } = {}) => {
      const { stopServer = true, releaseCamera = true } = options;
      stoppingRef.current = true;
      runningRef.current = false;
      pausedRef.current = false;
      clearTimers();
      closeTransport();
      const sid = sessionIdRef.current;
      sessionIdRef.current = null;
      if (stopServer && sid) {
        try {
          await apiJson(`/api/v1/sessions/${sid}/stop`, "POST");
        } catch {
          // Session may already be stopped
        }
      }
      if (releaseCamera) {
        if (streamRef.current) {
          streamRef.current.getTracks().forEach((track) => track.stop());
          streamRef.current = null;
        }
        if (videoRef.current) {
          videoRef.current.srcObject = null;
        }
      }
      setSessionId(null);
      setSessionInfo(null);
      setTracksSnapshot([]);
      setRecentEvents([]);
      setZones([]);
      overlayRef.current = {
        ...overlayRef.current,
        detections: [],
        landmarks: [],
        gestures: [],
        exercise: null,
        updatedAt: 0,
        zones: [],
        draftPoints: [],
      };
      metricsAccRef.current = { ...EMPTY_ACCUMULATOR };
      sentTimestampsRef.current = [];
      outstandingSeqRef.current = null;
      outstandingCaptureTsRef.current = null;
      lastE2eRef.current = null;
      encodingRef.current = false;
      stoppingRef.current = false;
    },
    [clearTimers, closeTransport],
  );

  const finishUnexpectedly = useCallback(
    async (message: string) => {
      await teardown({ stopServer: false, releaseCamera: true });
      setStatus("ended");
      setError(message);
    },
    [teardown],
  );

  const connectWs = useCallback(
    (sid: string, effective: TransportMode, stream: MediaStream | null): Promise<WebSocket> => {
      return new Promise((resolve, reject) => {
        const url = `${wsBaseUrl()}/api/v1/sessions/${sid}/stream`;
        let settled = false;
        let ws: WebSocket;
        try {
          ws = new WebSocket(url);
        } catch (err) {
          reject(err);
          return;
        }
        ws.binaryType = "arraybuffer";
        wsRef.current = ws;
        ws.onopen = () => {
          settled = true;
          reconnectAttemptsRef.current = 0;
          setNotice((current) => (current && current.startsWith("Reconnecting") ? null : current));
          resolve(ws);
          if (effective === "webrtc" && stream) {
            void setupRtc(sid, stream).catch(() => {
              void handleRtcFailure(stream);
            });
          }
        };
        ws.onmessage = (event) => {
          if (typeof event.data !== "string") return;
          let raw: unknown;
          try {
            raw = JSON.parse(event.data);
          } catch {
            return;
          }
          const parsed = wsMessageSchema.safeParse(raw);
          if (!parsed.success) return;
          const msg = parsed.data;
          if (msg.type === "detections") {
            if (msg.session_id !== sessionIdRef.current) return;
            overlayRef.current.detections = msg.detections;
            overlayRef.current.width = msg.source_width;
            overlayRef.current.height = msg.source_height;
            overlayRef.current.updatedAt = Date.now();
            overlayRef.current.mirror = formRef.current.mirror && formRef.current.sourceMode === "camera";
            const acc = metricsAccRef.current;
            acc.processedFps = msg.metrics.processed_fps;
            acc.inferenceMs = msg.inference_ms;
            acc.processingMs = msg.processing_ms;
            acc.activeTracks = msg.metrics.active_tracks ?? msg.detections.length;
            acc.uniqueTracks = msg.metrics.unique_tracks ?? acc.uniqueTracks;
            acc.droppedFrames = msg.metrics.dropped_frames;
            acc.classCounts = msg.metrics.class_counts ?? {};
            acc.runtime = msg.runtime;
            acc.device = msg.device ?? "";
            acc.modelId = msg.model_id;
            acc.trackEpoch = msg.track_epoch ?? acc.trackEpoch;
            acc.persistenceErrors = msg.metrics.persistence_errors ?? 0;
            acc.frameCount += 1;
            if (outstandingSeqRef.current !== null && msg.frame_id >= outstandingSeqRef.current) {
              if (outstandingCaptureTsRef.current !== null) {
                lastE2eRef.current = Math.max(0, performance.now() - outstandingCaptureTsRef.current);
              }
              outstandingSeqRef.current = null;
              outstandingCaptureTsRef.current = null;
              if (creditTimerRef.current !== null) {
                window.clearTimeout(creditTimerRef.current);
                creditTimerRef.current = null;
              }
            }
          } else if (msg.type === "landmarks") {
            if (msg.session_id !== sessionIdRef.current) return;
            overlayRef.current.landmarks = msg.sets;
            overlayRef.current.gestures = msg.gestures;
            overlayRef.current.exercise = msg.exercise ?? null;
            overlayRef.current.updatedAt = Date.now();
            metricsAccRef.current.exercise = msg.exercise ?? null;
            metricsAccRef.current.gestures = msg.gestures;
          } else if (msg.type === "zone_event") {
            if (msg.session_id !== sessionIdRef.current) return;
            const ev = msg.event;
            const row: EventRow = {
              id: `${ev.event_key}-${Date.now()}`,
              event_type: ev.event_type,
              label: ev.label,
              track_id: ev.track_id,
              zone_name: zoneNamesRef.current[ev.zone_key] ?? ev.zone_key.slice(0, 8),
              timestamp_ms: ev.timestamp_ms,
              dwell_ms: ev.dwell_ms,
              direction: ev.direction,
              reason: ev.reason,
              confidence: ev.confidence,
            };
            setRecentEvents((prev) => [row, ...prev].slice(0, 40));
          } else if (msg.type === "session_state") {
            if (msg.session_id !== sessionIdRef.current) return;
            if (msg.status === "STOPPED" || msg.status === "EXPIRED") {
              void finishUnexpectedly(msg.status === "EXPIRED" ? "Session expired after inactivity." : "Session stopped.");
            }
            setSessionInfo((prev) =>
              prev
                ? {
                    ...prev,
                    status: msg.status,
                    runtime: msg.runtime ?? prev.runtime,
                    device: msg.device ?? prev.device,
                    track_epoch: msg.track_epoch ?? prev.track_epoch,
                  }
                : prev,
            );
          } else if (msg.type === "config_ack") {
            configRevisionRef.current = msg.config_revision;
            setSessionInfo((prev) =>
              prev
                ? {
                    ...prev,
                    config_revision: msg.config_revision,
                    track_epoch: msg.track_epoch ?? prev.track_epoch,
                  }
                : prev,
            );
          } else if (msg.type === "error") {
            if (msg.frame_id !== undefined && outstandingSeqRef.current === msg.frame_id) {
              outstandingSeqRef.current = null;
              outstandingCaptureTsRef.current = null;
            }
            if (msg.code === "session_not_active") {
              void finishUnexpectedly(msg.message);
            } else if (msg.recoverable) {
              setNotice(`Frame notice: ${msg.message}`);
              window.setTimeout(() => setNotice((current) => (current === `Frame notice: ${msg.message}` ? null : current)), 3000);
            } else {
              setError(msg.message);
            }
          }
        };
        ws.onerror = () => {
          if (!settled) {
            settled = true;
            reject(new Error("WebSocket connection failed"));
          }
        };
        ws.onclose = (event) => {
          if (!settled) {
            settled = true;
            reject(new Error(`WebSocket closed before connecting (${event.code})`));
            return;
          }
          if (!runningRef.current || stoppingRef.current || wsRef.current !== ws) return;
          const nonRetryable = [4401, 4403, 4404, 4408, 4409, 1000];
          if (nonRetryable.includes(event.code) || reconnectAttemptsRef.current >= 3) {
            void finishUnexpectedly(
              event.code === 4408
                ? "Live session closed after inactivity."
                : "Stream disconnected. The session may have stopped; start it again.",
            );
            return;
          }
          reconnectAttemptsRef.current += 1;
          const delay = 500 * 2 ** (reconnectAttemptsRef.current - 1);
          setNotice(`Reconnecting to stream (attempt ${reconnectAttemptsRef.current}/3)…`);
          wsRef.current = null;
          reconnectTimerRef.current = window.setTimeout(() => {
            if (!runningRef.current || !sessionIdRef.current) return;
            connectWs(sid, effective, stream).catch(() => {
              void finishUnexpectedly("Unable to reconnect to the stream.");
            });
          }, delay);
        };
      });
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [finishUnexpectedly],
  );

  const setupRtc = useCallback(
    async (sid: string, stream: MediaStream) => {
      if (typeof RTCPeerConnection === "undefined") throw new Error("WebRTC unsupported");
      const pc = new RTCPeerConnection({ iceServers: [] });
      pcRef.current = pc;
      const track = stream.getVideoTracks()[0];
      if (!track) throw new Error("Camera track unavailable");
      pc.addTrack(track, stream);
      pc.onconnectionstatechange = () => {
        if (!runningRef.current) return;
        if (pc.connectionState === "failed" || pc.connectionState === "disconnected") {
          if (!fallbackRef.current) void handleRtcFailure(stream);
        }
      };
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      if (pc.iceGatheringState !== "complete") {
        await new Promise<void>((resolve) => {
          const timeout = window.setTimeout(resolve, 3000);
          pc.addEventListener("icegatheringstatechange", () => {
            if (pc.iceGatheringState === "complete") {
              window.clearTimeout(timeout);
              resolve();
            }
          });
        });
      }
      const local = pc.localDescription;
      if (!local?.sdp) throw new Error("Missing local SDP");
      const answer = await apiJson<{ sdp: string; type: string }>(`/api/v1/sessions/${sid}/rtc/offer`, "POST", {
        sdp: local.sdp,
        type: "offer",
      });
      if (pc.signalingState === "closed") return;
      await pc.setRemoteDescription({ type: answer.type as RTCSdpType, sdp: answer.sdp });
      setEffectiveTransportState("webrtc");
      effectiveTransportRef.current = "webrtc";
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const setEffectiveTransportState = (value: TransportMode) => {
    setEffectiveTransport(value);
    effectiveTransportRef.current = value;
  };

  const handleRtcFailure = useCallback(
    async (stream: MediaStream) => {
      if (fallbackRef.current || !runningRef.current) return;
      fallbackRef.current = true;
      setNotice("WebRTC failed; falling back to the bounded JPEG WebSocket transport.");
      const sid = sessionIdRef.current;
      closeTransport();
      clearTimers();
      if (sid) {
        try {
          await apiJson(`/api/v1/sessions/${sid}/stop`, "POST");
        } catch {
          // ignore
        }
      }
      sessionIdRef.current = null;
      await startSessionWithStream(stream, "ws");
      fallbackRef.current = false;
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [closeTransport, clearTimers],
  );

  const startCaptureLoop = useCallback(() => {
    const captureCanvas = captureCanvasRef.current ?? document.createElement("canvas");
    captureCanvasRef.current = captureCanvas;

    const sendFrame = () => {
      if (!runningRef.current || pausedRef.current || encodingRef.current) return;
      if (!binaryTransportRef.current) return;
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      if (outstandingSeqRef.current !== null) return;
      const form = formRef.current;
      let sourceCanvas: HTMLCanvasElement | HTMLVideoElement;
      let sourceWidth: number;
      let sourceHeight: number;
      if (form.sourceMode === "demo") {
        const demoCanvas = demoCanvasRef.current;
        if (!demoCanvas) return;
        const ctx = demoCanvas.getContext("2d");
        if (!ctx) return;
        drawSyntheticScene(ctx, frameSeqRef.current);
        sourceCanvas = demoCanvas;
        sourceWidth = SYNTHETIC_WIDTH;
        sourceHeight = SYNTHETIC_HEIGHT;
      } else {
        const video = videoRef.current;
        if (!video || video.readyState < 2 || video.videoWidth === 0) return;
        sourceCanvas = video;
        sourceWidth = video.videoWidth;
        sourceHeight = video.videoHeight;
      }
      const targetHeight = Number(form.resolution);
      const { width, height } = fitCaptureSize(sourceWidth, sourceHeight, targetHeight, form.maxWidth, form.maxHeight);
      if (captureCanvas.width !== width || captureCanvas.height !== height) {
        captureCanvas.width = width;
        captureCanvas.height = height;
      }
      const ctx = captureCanvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(sourceCanvas, 0, 0, width, height);
      encodingRef.current = true;
      const seq = frameSeqRef.current + 1;
      const captureTs = performance.now();
      captureCanvas.toBlob(
        (blob) => {
          encodingRef.current = false;
          if (!blob || !runningRef.current || pausedRef.current) return;
          const currentWs = wsRef.current;
          if (!currentWs || currentWs.readyState !== WebSocket.OPEN) return;
          blob
            .arrayBuffer()
            .then((buffer) => {
              if (!runningRef.current || pausedRef.current) return;
              const activeWs = wsRef.current;
              if (!activeWs || activeWs.readyState !== WebSocket.OPEN) return;
              if (outstandingSeqRef.current !== null) return;
              if (activeWs.bufferedAmount > 1_048_576) return;
              frameSeqRef.current = seq;
              const packet = packFramePacket(seq, captureTs, buffer);
              activeWs.send(packet);
              outstandingSeqRef.current = seq;
              outstandingCaptureTsRef.current = captureTs;
              sentTimestampsRef.current.push(captureTs);
              if (sentTimestampsRef.current.length > 240) sentTimestampsRef.current.shift();
              if (creditTimerRef.current !== null) window.clearTimeout(creditTimerRef.current);
              creditTimerRef.current = window.setTimeout(() => {
                if (outstandingSeqRef.current === seq) {
                  outstandingSeqRef.current = null;
                  outstandingCaptureTsRef.current = null;
                }
              }, 2200);
            })
            .catch(() => {
              encodingRef.current = false;
            });
        },
        "image/jpeg",
        0.78,
      );
    };

    const intervalMs = 1000 / Math.max(1, formRef.current.targetFps);
    const tick = () => {
      if (!runningRef.current) return;
      try {
        sendFrame();
      } catch {
        encodingRef.current = false;
      }
      captureTimerRef.current = window.setTimeout(tick, intervalMs);
    };
    captureTimerRef.current = window.setTimeout(tick, 0);
  }, []);

  const startSessionWithStream = useCallback(
    async (stream: MediaStream | null, requestedTransport: TransportMode) => {
      const form = formRef.current;
      const isDemo = form.sourceMode === "demo";
      const effective: TransportMode = isDemo ? "ws" : requestedTransport;
      const config = buildConfig();
      const created = sessionSchema.parse(
        await apiJson("/api/v1/sessions", "POST", {
          name: `${isDemo ? "Simulated demo" : "Live camera"} · ${mode}`,
          source_type: isDemo ? "demo" : "live",
          transport: effective,
          mode: isDemo ? "detect" : config.mode,
          model_id: isDemo ? "demo-synthetic" : modelId,
          runtime: isDemo ? "fake" : runtime,
          device: isDemo ? "cpu" : "auto",
          config: { ...config, mode: isDemo ? "detect" : config.mode },
        }),
      );
      sessionIdRef.current = created.id;
      configRevisionRef.current = created.config_revision;
      setSessionId(created.id);
      setSessionInfo(created);
      setEffectiveTransportState(effective);
      const started = sessionSchema.parse(await apiJson(`/api/v1/sessions/${created.id}/start`, "POST"));
      setSessionInfo(started);
      setSessionInfo((prev) =>
        prev
          ? {
              ...prev,
              runtime: started.runtime,
              device: started.device,
              track_epoch: started.track_epoch,
              config_revision: started.config_revision,
            }
          : prev,
      );
      metricsAccRef.current = {
        ...EMPTY_ACCUMULATOR,
        runtime: started.runtime ?? "",
        device: started.device ?? "",
        modelId: started.model_id,
        trackEpoch: started.track_epoch,
      };
      frameSeqRef.current = 0;
      outstandingSeqRef.current = null;
      outstandingCaptureTsRef.current = null;
      sentTimestampsRef.current = [];
      overlayRef.current = {
        ...overlayRef.current,
        width: isDemo ? SYNTHETIC_WIDTH : overlayRef.current.width,
        height: isDemo ? SYNTHETIC_HEIGHT : overlayRef.current.height,
        detections: [],
        landmarks: [],
        gestures: [],
        exercise: null,
        updatedAt: 0,
        mirror: form.mirror && !isDemo,
        zones: overlayRef.current.zones,
        draftPoints: [],
      };
      await refreshZones(created.id);
      binaryTransportRef.current = effective === "ws";
      await connectWs(created.id, effective, stream);
      runningRef.current = true;
      pausedRef.current = false;
      setStatus("active");
      if (effective === "ws") {
        startCaptureLoop();
      }
      statsTimerRef.current = window.setInterval(() => {
        const acc = metricsAccRef.current;
        const now = performance.now();
        const recent = sentTimestampsRef.current.filter((ts) => now - ts <= 2000);
        sentTimestampsRef.current = recent;
        const inputFps = pausedRef.current ? 0 : recent.length / 2;
        setLiveStats({
          inputFps: Math.round(inputFps * 10) / 10,
          processedFps: pausedRef.current ? 0 : acc.processedFps,
          inferenceMs: acc.inferenceMs,
          processingMs: acc.processingMs,
          e2eMs: effectiveTransportRef.current === "ws" ? lastE2eRef.current : null,
          droppedFrames: acc.droppedFrames,
          activeTracks: acc.activeTracks,
          uniqueTracks: acc.uniqueTracks,
          classCounts: acc.classCounts,
          runtime: acc.runtime || started.runtime || "",
          device: acc.device || started.device || "",
          modelId: acc.modelId || started.model_id,
          trackEpoch: acc.trackEpoch,
          persistenceErrors: acc.persistenceErrors,
          frameCount: acc.frameCount,
          exercise: acc.exercise,
          gestures: acc.gestures,
        });
        setTracksSnapshot(
          overlayRef.current.detections.map((det) => ({
            track_id: det.track_id ?? "?",
            label: det.label,
            confidence: det.confidence,
            track_age: det.track_age ?? 0,
          })),
        );
      }, 250);
      pingTimerRef.current = window.setInterval(() => {
        const ws = wsRef.current;
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "ping" }));
        }
      }, 8000);
    },
    [buildConfig, connectWs, mode, modelId, refreshZones, runtime, startCaptureLoop],
  );

  const openCamera = useCallback(async (nextFacing: "user" | "environment", nextDeviceId: string) => {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera API unavailable. Use localhost or HTTPS in a modern browser.");
    }
    const videoConstraints: MediaTrackConstraints = nextDeviceId
      ? { deviceId: { exact: nextDeviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }
      : { facingMode: { ideal: nextFacing }, width: { ideal: 1920 }, height: { ideal: 1080 } };
    const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
    const video = videoRef.current;
    if (video) {
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      try {
        await video.play();
      } catch {
        // autoplay after explicit start should normally succeed; muted + playsInline helps Safari
      }
    }
    if (streamRef.current && streamRef.current !== stream) {
      streamRef.current.getTracks().forEach((track) => track.stop());
    }
    streamRef.current = stream;
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      setDevices(all.filter((device) => device.kind === "videoinput"));
    } catch {
      // enumeration optional
    }
    return stream;
  }, []);

  const handleStart = useCallback(async () => {
    if (status === "starting" || status === "stopping") return;
    setError(null);
    setNotice(null);
    setRecentEvents([]);
    setStatus("starting");
    fallbackRef.current = false;
    try {
      let stream: MediaStream | null = null;
      if (sourceMode === "camera") {
        stream = await openCamera(facingMode, deviceId);
      } else {
        if (!demoAvailable) {
          throw new Error("Demo mode is disabled on the API. Start the API with DEMO_MODE=true (`make demo`).");
        }
        const canvas = demoCanvasRef.current;
        if (canvas) {
          canvas.width = SYNTHETIC_WIDTH;
          canvas.height = SYNTHETIC_HEIGHT;
          const ctx = canvas.getContext("2d");
          if (ctx) drawSyntheticScene(ctx, 0);
        }
      }
      await startSessionWithStream(stream, sourceMode === "demo" ? "ws" : transport);
    } catch (err) {
      setStatus("error");
      setError(permissionErrorMessage(err));
      await teardown({ stopServer: true, releaseCamera: true });
      setStatus("error");
    }
  }, [demoAvailable, deviceId, facingMode, openCamera, sourceMode, startSessionWithStream, status, teardown, transport]);

  const handleStop = useCallback(async () => {
    if (status === "stopping") return;
    setStatus("stopping");
    await teardown({ stopServer: true, releaseCamera: true });
    setStatus("idle");
    setNotice(null);
    setDraftPoints([]);
    setEditMode(null);
  }, [status, teardown]);

  const handlePause = useCallback(() => {
    if (!runningRef.current) return;
    if (pausedRef.current) {
      pausedRef.current = false;
      setStatus("active");
    } else {
      pausedRef.current = true;
      outstandingSeqRef.current = null;
      outstandingCaptureTsRef.current = null;
      setStatus("paused");
    }
  }, []);

  const scheduleConfigPatch = useCallback(
    (overrides?: { confidence?: number; classes?: number[] | null; mirror?: boolean }) => {
      if (!runningRef.current || !sessionIdRef.current) return;
      if (configPatchTimerRef.current !== null) window.clearTimeout(configPatchTimerRef.current);
      configPatchTimerRef.current = window.setTimeout(async () => {
        const sid = sessionIdRef.current;
        if (!sid) return;
        try {
          const response = await apiJson<{ revision: number; track_epoch: number }>(
            `/api/v1/sessions/${sid}/config`,
            "PATCH",
            {
              expected_revision: configRevisionRef.current,
              config: buildConfig(undefined, overrides?.classes, overrides?.confidence),
            },
          );
          configRevisionRef.current = response.revision;
          setSessionInfo((prev) =>
            prev ? { ...prev, config_revision: response.revision, track_epoch: response.track_epoch } : prev,
          );
        } catch (err) {
          setNotice(`Configuration update failed: ${err instanceof Error ? err.message : "unknown error"}`);
        }
      }, 350);
    },
    [buildConfig],
  );

  const switchCamera = useCallback(
    async (nextFacing: "user" | "environment", nextDeviceId: string) => {
      if (sourceMode !== "camera") return;
      setError(null);
      try {
        const newStream = await openCamera(nextFacing, nextDeviceId);
        if (runningRef.current) {
          const wasPaused = pausedRef.current;
          await teardown({ stopServer: true, releaseCamera: false });
          await startSessionWithStream(newStream, transport);
          if (wasPaused) {
            pausedRef.current = true;
            setStatus("paused");
          }
        }
      } catch (err) {
        setError(permissionErrorMessage(err));
      }
    },
    [openCamera, sourceMode, startSessionWithStream, teardown, transport],
  );

  const handleCanvasPointer = useCallback(
    (point: NormalizedPoint | null) => {
      if (!editMode || !point) return;
      setDraftPoints((prev) => {
        if (editMode === "tripwire") return prev.length >= 2 ? prev : [...prev, point];
        return [...prev, point].slice(0, 32);
      });
    },
    [editMode],
  );

  const saveDraftZone = useCallback(async () => {
    const sid = sessionIdRef.current;
    if (!sid) {
      setZoneError("Start a session before saving zones.");
      return;
    }
    if (!editMode) return;
    if (editMode === "zone" && draftPoints.length < 3) {
      setZoneError("A polygon zone needs at least 3 points.");
      return;
    }
    if (editMode === "tripwire" && draftPoints.length !== 2) {
      setZoneError("A tripwire needs exactly 2 points.");
      return;
    }
    setZoneError(null);
    try {
      await apiJson(`/api/v1/sessions/${sid}/zones`, "POST", {
        kind: editMode,
        name: editMode === "zone" ? `Zone ${zones.length + 1}` : `Tripwire ${zones.length + 1}`,
        points: draftPoints.map((p) => [Number(p[0].toFixed(5)), Number(p[1].toFixed(5))]),
        direction: "both",
        min_confidence: 0.0,
      });
      setDraftPoints([]);
      setEditMode(null);
      await refreshZones(sid);
    } catch (err) {
      setZoneError(err instanceof Error ? err.message : "Unable to save zone");
    }
  }, [draftPoints, editMode, refreshZones, zones.length]);

  const loadDemoZones = useCallback(async () => {
    const sid = sessionIdRef.current;
    if (!sid) return;
    setZoneError(null);
    try {
      await apiJson(`/api/v1/sessions/${sid}/zones`, "POST", {
        kind: "zone",
        name: "Center demo zone",
        points: [
          [0.35, 0.2],
          [0.65, 0.2],
          [0.65, 0.8],
          [0.35, 0.8],
        ],
        direction: "both",
        min_confidence: 0.0,
      });
      await apiJson(`/api/v1/sessions/${sid}/zones`, "POST", {
        kind: "tripwire",
        name: "Vertical tripwire x=0.5",
        points: [
          [0.5, 0.1],
          [0.5, 0.9],
        ],
        direction: "both",
        min_confidence: 0.0,
      });
      await refreshZones(sid);
    } catch (err) {
      setZoneError(err instanceof Error ? err.message : "Unable to add demo zones");
    }
  }, [refreshZones]);

  const deleteZone = useCallback(
    async (zoneKey: string) => {
      const sid = sessionIdRef.current;
      if (!sid) return;
      try {
        await apiJson(`/api/v1/sessions/${sid}/zones/${zoneKey}`, "DELETE");
        await refreshZones(sid);
      } catch (err) {
        setZoneError(err instanceof Error ? err.message : "Unable to disable zone");
      }
    },
    [refreshZones],
  );

  useEffect(() => {
    return () => {
      runningRef.current = false;
      stoppingRef.current = true;
      clearTimers();
      closeTransport();
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
      const sid = sessionIdRef.current;
      if (sid) {
        const csrf = getCsrfToken();
        void fetch(`/api/v1/sessions/${sid}/stop`, {
          method: "POST",
          credentials: "include",
          keepalive: true,
          headers: csrf ? { "X-CSRF-Token": csrf } : {},
        }).catch(() => undefined);
      }
    };
  }, [clearTimers, closeTransport]);

  useEffect(() => {
    if (status === "active" && sourceMode === "demo") {
      // Keep the synthetic background canvas visible and drawn even before frames arrive.
      const canvas = demoCanvasRef.current;
      if (canvas) {
        canvas.width = SYNTHETIC_WIDTH;
        canvas.height = SYNTHETIC_HEIGHT;
        drawSyntheticScene(canvas.getContext("2d")!, 0);
      }
    }
  }, [status, sourceMode]);

  const displayModelId = sourceMode === "demo" ? "demo-synthetic" : modelId;
  const classLabels = activeModel?.labels ?? [];
  const filteredLabels = classLabels
    .map((label, index) => ({ label, index }))
    .filter((entry) => entry.label.toLowerCase().includes(classSearch.toLowerCase().trim()));

  return (
    <div className="space-y-5">
      <PageHeader
        title="Live camera &amp; demo"
        description="Explicit camera permission, bounded latest-frame transport, session-scoped ByteTrack IDs and local Canvas overlay. Camera frames are processed locally and never saved by default."
        actions={
          sessionId ? (
            <Button asChild variant="outline" size="sm">
              <Link href={`/sessions/${sessionId}`}>
                <Video className="h-4 w-4" aria-hidden />
                Session history
              </Link>
            </Button>
          ) : null
        }
      />

      {sourceMode === "demo" ? (
        <Alert variant="warning">
          <strong>Simulated demo mode.</strong> The preview is a synthetic scene of colored shapes processed by a
          deterministic fake detector — not real recognition, not model quality. Clearly labeled everywhere.
        </Alert>
      ) : null}
      {sourceMode === "demo" && !demoAvailable ? (
        <Alert variant="warning">
          Demo mode is disabled on the API. Start it with <code className="rounded bg-muted px-1">DEMO_MODE=true</code> (or{" "}
          <code className="rounded bg-muted px-1">make demo</code>). Camera mode still works.
        </Alert>
      ) : null}
      {error ? <Alert variant="error">{error}</Alert> : null}
      {notice ? <Alert variant={notice.startsWith("WebRTC failed") || notice.startsWith("Reconnecting") ? "warning" : "info"}>{notice}</Alert> : null}
      {activeModel && sourceMode === "camera" ? (
        (() => {
          const runtimeKey = runtime === "pytorch" ? "pytorch" : runtime === "auto" ? "pytorch" : "onnx";
          const artifact = activeModel.runtimes[runtimeKey];
          if (artifact && artifact.filename && !artifact.verified) {
            return (
              <Alert variant="warning">
                The selected model artifact is not verified or is missing. Run{" "}
                <code className="rounded bg-muted px-1">make models</code>
                {runtimeKey === "onnx" ? " and make export-onnx" : ""} before starting.
              </Alert>
            );
          }
          return null;
        })()
      ) : null}

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1.55fr)_minmax(0,1fr)]">
        <div className="space-y-4">
          <Card className="overflow-hidden">
            <div
              ref={stageRef}
              className="relative aspect-video w-full overflow-hidden rounded-t-lg bg-black"
            >
              <video
                ref={videoRef}
                className="absolute inset-0 h-full w-full object-contain"
                style={{
                  transform: mirror && sourceMode === "camera" ? "scaleX(-1)" : undefined,
                  visibility: sourceMode === "camera" ? "visible" : "hidden",
                }}
                muted
                playsInline
                aria-label="Local camera preview"
              />
              <canvas
                ref={demoCanvasRef}
                width={SYNTHETIC_WIDTH}
                height={SYNTHETIC_HEIGHT}
                className="absolute inset-0 h-full w-full object-contain"
                style={{ visibility: sourceMode === "demo" ? "visible" : "hidden" }}
                aria-label="Synthetic demo scene"
              />
              <VisionCanvas
                stageRef={stageRef}
                stateRef={overlayRef}
                onPointerNormalized={handleCanvasPointer}
                className={`absolute inset-0 h-full w-full ${editMode ? "cursor-crosshair" : ""}`}
                ariaLabel="Detection, landmark and zone overlay"
              />
              {status === "idle" || status === "error" || status === "ended" ? (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-black/70 px-6 text-center">
                  <Camera className="h-8 w-8 text-muted-foreground" aria-hidden />
                  <p className="text-sm font-medium">
                    {sourceMode === "demo" ? "Simulated scene ready" : "Camera preview is off"}
                  </p>
                  <p className="max-w-md text-xs text-muted-foreground">
                    {sourceMode === "demo"
                      ? "Press Start demo to stream synthetic frames through the real bounded WebSocket pipeline."
                      : "Press Start camera to grant permission explicitly. Nothing is captured or streamed before you click."}
                  </p>
                </div>
              ) : null}
              {status === "paused" ? (
                <div className="absolute inset-0 flex items-center justify-center bg-black/50">
                  <Badge variant="warning" className="px-4 py-1.5 text-sm">
                    Paused — no frames are being submitted
                  </Badge>
                </div>
              ) : null}
              <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap items-center gap-2">
                {status === "active" ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-black/70 px-2.5 py-1 text-xs font-medium text-emerald-300">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400" aria-hidden />
                    ACTIVE · {effectiveTransport === "webrtc" ? "WebRTC media" : "WS JPEG"}
                  </span>
                ) : status === "starting" ? (
                  <Badge variant="warning">Starting…</Badge>
                ) : status === "stopping" ? (
                  <Badge variant="secondary">Stopping…</Badge>
                ) : status === "paused" ? (
                  <Badge variant="warning">Paused</Badge>
                ) : null}
                {sourceMode === "demo" ? (
                  <span className="rounded-full bg-amber-500/90 px-2.5 py-1 text-xs font-semibold text-black">
                    SIMULATED · fake detector
                  </span>
                ) : null}
                {editMode ? (
                  <span className="rounded-full bg-pink-500/90 px-2.5 py-1 text-xs font-semibold text-black">
                    Editing {editMode} · click preview to add points ({draftPoints.length})
                  </span>
                ) : null}
              </div>
            </div>
            <CardContent className="space-y-3 p-4">
              <div className="flex flex-wrap items-center gap-2">
                {status === "idle" || status === "error" || status === "ended" ? (
                  <Button onClick={() => void handleStart()}>
                    <Play className="h-4 w-4" aria-hidden />
                    {sourceMode === "demo" ? "Start demo" : "Start camera"}
                  </Button>
                ) : (
                  <>
                    <Button onClick={handlePause} variant="secondary" disabled={status === "starting" || status === "stopping"}>
                      {status === "paused" ? <Play className="h-4 w-4" aria-hidden /> : <Pause className="h-4 w-4" aria-hidden />}
                      {status === "paused" ? "Resume" : "Pause"}
                    </Button>
                    <Button onClick={() => void handleStop()} variant="destructive" disabled={status === "stopping"}>
                      <CircleStop className="h-4 w-4" aria-hidden />
                      Stop
                    </Button>
                  </>
                )}
                <Button
                  variant="outline"
                  onClick={() => {
                    if (isActive) {
                      void handleStop().then(() => void handleStart());
                    } else {
                      void handleStart();
                    }
                  }}
                  disabled={status === "starting" || status === "stopping" || (sourceMode === "demo" && !demoAvailable)}
                >
                  <RefreshCw className="h-4 w-4" aria-hidden />
                  Restart session
                </Button>
                <span className="text-xs text-muted-foreground">
                  {sessionId ? `Session ${shortId(sessionId)} · epoch ${sessionInfo?.track_epoch ?? 1}` : "No active session"}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
                {[
                  ["Input FPS", liveStats.inputFps.toFixed(1)],
                  ["Processed FPS", liveStats.processedFps.toFixed(1)],
                  ["Inference", liveStats.inferenceMs != null ? `${liveStats.inferenceMs.toFixed(1)} ms` : "—"],
                  ["Processing", liveStats.processingMs != null ? `${liveStats.processingMs.toFixed(1)} ms` : "—"],
                  [
                    effectiveTransport === "ws" ? "Est. E2E (same clock)" : "E2E latency",
                    effectiveTransport === "ws" && liveStats.e2eMs != null ? `${liveStats.e2eMs.toFixed(0)} ms` : effectiveTransport === "webrtc" ? "N/A (PTS)" : "—",
                  ],
                  ["Dropped", String(liveStats.droppedFrames)],
                  ["Active / unique tracks", `${liveStats.activeTracks} / ${liveStats.uniqueTracks}`],
                  ["Runtime", liveStats.runtime || "—"],
                ].map(([label, value]) => (
                  <div key={label} className="rounded-md border border-border/70 bg-background/40 px-2.5 py-2">
                    <p className="text-[10px] uppercase tracking-wide text-muted-foreground">{label}</p>
                    <p className="mt-0.5 truncate text-sm font-semibold tabular-nums">{value}</p>
                  </div>
                ))}
              </div>
              <p className="text-[11px] text-muted-foreground">
                Measurements are kept separate: input FPS is measured from frames submitted by this browser; processed FPS,
                inference and processing latency come from the server; estimated E2E uses the browser monotonic clock only
                for WebSocket frames (server wall-clock is never subtracted from browser time). Dropped frames come from
                the bounded latest-frame mailbox and admission checks.
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Session controls</CardTitle>
              <CardDescription>
                Model, mode, resolution and transport are locked while active — stop to change them. Confidence, class
                filter, mirror and zones can change live with revisioned configuration.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div className="space-y-1.5">
                  <Label>Input source</Label>
                  <div className="flex rounded-md border border-border p-0.5">
                    {(["camera", "demo"] as SourceMode[]).map((value) => (
                      <button
                        key={value}
                        type="button"
                        disabled={controlsLocked}
                        onClick={() => setSourceMode(value)}
                        className={`flex-1 rounded px-2 py-1.5 text-xs font-medium transition-colors disabled:opacity-60 ${
                          sourceMode === value ? "bg-primary/20 text-primary" : "text-muted-foreground hover:text-foreground"
                        }`}
                      >
                        {value === "camera" ? "Camera / phone" : "Simulated demo"}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="live-transport">Transport</Label>
                  <Select
                    id="live-transport"
                    value={transport}
                    disabled={controlsLocked || sourceMode === "demo"}
                    onChange={(event) => setTransport(event.target.value as TransportMode)}
                  >
                    <option value="ws">Bounded JPEG WebSocket (MVP)</option>
                    <option value="webrtc">WebRTC media + WS metadata</option>
                  </Select>
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="live-mode">Vision mode</Label>
                  <Select
                    id="live-mode"
                    value={sourceMode === "demo" ? "detect" : mode}
                    disabled={controlsLocked || sourceMode === "demo"}
                    onChange={(event) => setMode(event.target.value)}
                  >
                    {modes.map((value) => (
                      <option key={value} value={value}>
                        {value}
                      </option>
                    ))}
                  </Select>
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="live-resolution">Capture resolution</Label>
                  <Select
                    id="live-resolution"
                    value={resolution}
                    disabled={controlsLocked || sourceMode === "demo"}
                    onChange={(event) => setResolution(event.target.value)}
                  >
                    <option value="480">480p</option>
                    <option value="720">720p</option>
                    <option value="1080">1080p</option>
                  </Select>
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="live-inference-size">Detector input size</Label>
                  <Select
                    id="live-inference-size"
                    value={inferenceSize}
                    disabled={controlsLocked || sourceMode === "demo" || runtime.startsWith("onnx")}
                    onChange={(event) => setInferenceSize(event.target.value)}
                  >
                    <option value="640">640 (fast)</option>
                    <option value="960">960 (balanced)</option>
                    <option value="1280">1280 (small objects)</option>
                  </Select>
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="live-model">Model</Label>
                  <Select
                    id="live-model"
                    value={displayModelId}
                    disabled={controlsLocked || sourceMode === "demo"}
                    onChange={(event) => setModelId(event.target.value)}
                  >
                    {sourceMode === "demo" ? (
                      <option value="demo-synthetic">demo-synthetic (fake)</option>
                    ) : (
                      selectableModels.map((entry) => (
                        <option key={entry.id} value={entry.id}>
                          {entry.id} · {entry.display_name}
                        </option>
                      ))
                    )}
                  </Select>
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="live-runtime">Runtime</Label>
                  <Select
                    id="live-runtime"
                    value={sourceMode === "demo" ? "fake" : runtime}
                    disabled={controlsLocked || sourceMode === "demo"}
                    onChange={(event) => setRuntime(event.target.value)}
                  >
                    <option value="auto">auto (verified MPS → CPU)</option>
                    <option value="pytorch">pytorch</option>
                    <option value="onnx">onnx (CPU)</option>
                    <option value="onnx-coreml">onnx (CoreML)</option>
                    <option value="fake">fake (demo/test only)</option>
                  </Select>
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="live-device">Camera device</Label>
                  <Select
                    id="live-device"
                    value={deviceId}
                    disabled={sourceMode !== "camera" || status === "starting" || status === "stopping"}
                    onChange={(event) => {
                      const next = event.target.value;
                      setDeviceId(next);
                      void switchCamera(facingMode, next);
                    }}
                  >
                    <option value="">Default ({facingMode === "user" ? "front" : "rear"})</option>
                    {devices
                      .filter((device) => device.deviceId)
                      .map((device, index) => (
                        <option key={device.deviceId} value={device.deviceId}>
                          {device.label || `Camera ${index + 1}`}
                        </option>
                      ))}
                  </Select>
                </div>
                <div className="space-y-1.5">
                  <Label>Camera facing</Label>
                  <div className="flex rounded-md border border-border p-0.5">
                    {(["user", "environment"] as const).map((value) => (
                      <button
                        key={value}
                        type="button"
                        disabled={sourceMode !== "camera" || status === "starting" || status === "stopping"}
                        onClick={() => {
                          setFacingMode(value);
                          void switchCamera(value, "");
                        }}
                        className={`flex-1 rounded px-2 py-1.5 text-xs font-medium disabled:opacity-60 ${
                          facingMode === value ? "bg-primary/20 text-primary" : "text-muted-foreground"
                        }`}
                      >
                        {value === "user" ? "Front" : "Rear"}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div className="grid gap-4 lg:grid-cols-2">
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <Label htmlFor="live-confidence">Confidence threshold</Label>
                    <span className="tabular-nums text-muted-foreground">{confidence.toFixed(2)}</span>
                  </div>
                  <Slider
                    id="live-confidence"
                    min={0.05}
                    max={0.95}
                    step={0.01}
                    value={confidence}
                    onChange={(event) => {
                      const value = Number(event.target.value);
                      setConfidence(value);
                      scheduleConfigPatch({ confidence: value });
                    }}
                  />
                  <p className="text-[11px] text-muted-foreground">
                    Higher thresholds reduce false positives but can miss small, distant, poorly lit or occluded objects.
                    Detector confidence is not a calibrated probability. For better recall on a phone, use
                    <strong> yolo11s</strong> with <strong>960–1080p capture</strong> and detector input
                    <strong>960</strong>; ONNX runtime stays fixed at 640.
                  </p>
                </div>
                <details className="relative rounded-md border border-border/70 p-3">
                  <summary className="cursor-pointer text-xs font-medium">
                    Class filter:{" "}
                    {selectedClasses === null
                      ? `all ${classLabels.length} classes`
                      : selectedClasses.length === 0
                        ? "none selected (detector still runs)"
                        : `${selectedClasses.length} selected`}
                  </summary>
                  <div className="mt-2 space-y-2">
                    <input
                      type="search"
                      value={classSearch}
                      onChange={(event) => setClassSearch(event.target.value)}
                      placeholder="Search classes…"
                      className="h-8 w-full rounded-md border border-input bg-background/60 px-2 text-xs"
                      aria-label="Search classes"
                    />
                    <div className="flex gap-2">
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        onClick={() => {
                          setSelectedClasses(null);
                          scheduleConfigPatch({ classes: null });
                        }}
                      >
                        All classes
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        onClick={() => {
                          setSelectedClasses([]);
                          scheduleConfigPatch({ classes: [] });
                        }}
                      >
                        Clear
                      </Button>
                    </div>
                    <div className="max-h-52 space-y-1 overflow-y-auto pr-1">
                      {filteredLabels.map(({ label, index }) => {
                        const checked = selectedClasses === null || selectedClasses.includes(index);
                        return (
                          <label key={index} className="flex items-center gap-2 text-xs">
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={(event) => {
                                const base = selectedClasses === null ? classLabels.map((_, i) => i) : [...selectedClasses];
                                const next = event.target.checked
                                  ? Array.from(new Set([...base, index])).sort((a, b) => a - b)
                                  : base.filter((value) => value !== index);
                                setSelectedClasses(next);
                                scheduleConfigPatch({ classes: next });
                              }}
                            />
                            <span className="text-muted-foreground">{index}</span>
                            <span>{label}</span>
                          </label>
                        );
                      })}
                    </div>
                  </div>
                </details>
              </div>

              <div className="flex flex-wrap items-center gap-5 text-sm">
                <label className="flex items-center gap-2">
                  <Switch
                    checked={mirror}
                    onCheckedChange={(checked) => {
                      setMirror(checked);
                      scheduleConfigPatch({ mirror: checked });
                    }}
                    label="Mirror selfie preview"
                  />
                  Mirror preview
                </label>
                <label className="flex items-center gap-2">
                  <Switch checked={showZones} onCheckedChange={setShowZones} label="Show zones" />
                  Show zones
                </label>
                <label className="flex items-center gap-2">
                  <Switch checked={showLabels} onCheckedChange={setShowLabels} label="Show labels" />
                  Show labels
                </label>
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Class counts (active detections)</CardTitle>
              <CardDescription>Anonymous detections only. Track IDs are session-scoped, not identities.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-2">
              {Object.entries(liveStats.classCounts).length ? (
                Object.entries(liveStats.classCounts)
                  .sort((a, b) => b[1] - a[1])
                  .map(([label, count]) => {
                    const max = Math.max(...Object.values(liveStats.classCounts));
                    return (
                      <div key={label}>
                        <div className="flex justify-between text-xs">
                          <span>{label}</span>
                          <span className="tabular-nums">{count}</span>
                        </div>
                        <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-muted">
                          <div className="h-full rounded-full bg-primary" style={{ width: `${(count / max) * 100}%` }} />
                        </div>
                      </div>
                    );
                  })
              ) : (
                <p className="text-sm text-muted-foreground">No active detections yet.</p>
              )}
              {liveStats.persistenceErrors > 0 ? (
                <p className="text-xs text-warning">
                  {liveStats.persistenceErrors} persistence error(s) occurred; last events may not be durable.
                </p>
              ) : null}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Active tracks</CardTitle>
              <CardDescription>Track IDs can change after occlusion, loss or session restart (epoch {liveStats.trackEpoch}).</CardDescription>
            </CardHeader>
            <CardContent>
              {tracksSnapshot.length ? (
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Track</TableHead>
                      <TableHead>Label</TableHead>
                      <TableHead>Confidence</TableHead>
                      <TableHead>Age</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {tracksSnapshot.map((track, index) => (
                      <TableRow key={`${track.track_id}-${index}`}>
                        <TableCell className="font-mono text-xs">#{track.track_id}</TableCell>
                        <TableCell>{track.label}</TableCell>
                        <TableCell className="tabular-nums">{(track.confidence * 100).toFixed(0)}%</TableCell>
                        <TableCell className="tabular-nums">{track.track_age}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              ) : (
                <p className="text-sm text-muted-foreground">No tracked objects in the current frame.</p>
              )}
            </CardContent>
          </Card>

          {mode !== "detect" || liveStats.exercise || liveStats.gestures.length > 0 ? (
            <Card>
              <CardHeader>
                <CardTitle>Landmarks, gestures &amp; exercise</CardTitle>
                <CardDescription>
                  Experimental only — not medical advice and not biometric identity recognition.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-sm">
                {liveStats.gestures.length ? (
                  liveStats.gestures.map((gesture, index) => (
                    <p key={index} className="flex justify-between">
                      <span>
                        {gesture.handedness ?? "Hand"} hand
                      </span>
                      <Badge variant="accent">
                        {gesture.gesture} · {(gesture.confidence * 100).toFixed(0)}%
                      </Badge>
                    </p>
                  ))
                ) : (
                  <p className="text-muted-foreground">No hand gestures detected in the latest frame.</p>
                )}
                {liveStats.exercise ? (
                  <p className="flex justify-between">
                    <span>Experimental {liveStats.exercise.exercise.replace("_", " ")} reps</span>
                    <span className="tabular-nums">
                      {liveStats.exercise.reps} (L {liveStats.exercise.left_reps} / R {liveStats.exercise.right_reps})
                    </span>
                  </p>
                ) : null}
              </CardContent>
            </Card>
          ) : null}

          <Card>
            <CardHeader className="flex flex-row items-start justify-between gap-2">
              <div>
                <CardTitle>Zones &amp; tripwires</CardTitle>
                <CardDescription>Normalized coordinates; edits apply live to the active session.</CardDescription>
              </div>
              <div className="flex flex-wrap gap-1">
                <Button
                  size="sm"
                  variant={editMode === "zone" ? "default" : "outline"}
                  disabled={!isActive}
                  onClick={() => {
                    setEditMode(editMode === "zone" ? null : "zone");
                    setDraftPoints([]);
                    setZoneError(null);
                  }}
                >
                  <Crosshair className="h-3.5 w-3.5" aria-hidden />
                  Zone
                </Button>
                <Button
                  size="sm"
                  variant={editMode === "tripwire" ? "default" : "outline"}
                  disabled={!isActive}
                  onClick={() => {
                    setEditMode(editMode === "tripwire" ? null : "tripwire");
                    setDraftPoints([]);
                    setZoneError(null);
                  }}
                >
                  Tripwire
                </Button>
              </div>
            </CardHeader>
            <CardContent className="space-y-3">
              {zoneError ? <Alert variant="warning">{zoneError}</Alert> : null}
              {editMode ? (
                <div className="rounded-md border border-pink-500/30 bg-pink-500/10 p-3 text-xs">
                  <p className="font-medium">
                    {editMode === "zone"
                      ? "Click at least 3 points on the preview to outline a polygon zone."
                      : "Click 2 points on the preview to draw a finite tripwire (line crossing uses segment intersection)."}
                  </p>
                  <p className="mt-1 text-muted-foreground">
                    Points: {draftPoints.map((p) => `(${p[0].toFixed(2)}, ${p[1].toFixed(2)})`).join(" ") || "none"}
                  </p>
                  <div className="mt-2 flex gap-2">
                    <Button size="sm" onClick={() => void saveDraftZone()}>
                      Save {editMode}
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        setEditMode(null);
                        setDraftPoints([]);
                      }}
                    >
                      Cancel
                    </Button>
                  </div>
                </div>
              ) : null}
              {zones.length ? (
                <div className="space-y-2">
                  {zones.map((zone) => (
                    <div key={`${zone.zone_key}-${zone.revision}`} className="flex items-center justify-between gap-2 rounded-md border border-border/70 px-3 py-2">
                      <div>
                        <p className="text-sm font-medium">{zone.name}</p>
                        <p className="text-[11px] text-muted-foreground">
                          {zone.kind} r{zone.revision} · {zone.points.length} pts · direction {zone.direction}
                        </p>
                      </div>
                      <Button
                        size="icon"
                        variant="ghost"
                        aria-label={`Disable ${zone.name}`}
                        disabled={!isActive}
                        onClick={() => void deleteZone(zone.zone_key)}
                      >
                        <Trash2 className="h-4 w-4" aria-hidden />
                      </Button>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">
                  No zones yet. Start a session, then draw a zone or tripwire on the preview.
                </p>
              )}
              {isActive && sourceMode === "demo" ? (
                <Button size="sm" variant="outline" onClick={() => void loadDemoZones()}>
                  Add demo center zone + vertical tripwire
                </Button>
              ) : null}
              <p className="text-[11px] text-muted-foreground">
                Default anchor is the bottom-center of each bounding box (ground-like scenes); center mode is configurable
                through the session config API. Entry/exit use hysteresis and cooldown; tripwires require finite segment
                intersection, not an infinite line.
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Live events</CardTitle>
              <CardDescription>Metadata events emitted by the zone/tripwire engine (no frames stored).</CardDescription>
            </CardHeader>
            <CardContent>
              {recentEvents.length ? (
                <div className="space-y-1.5">
                  {recentEvents.map((event) => (
                    <div key={event.id} className="flex items-start justify-between gap-2 rounded-md border border-border/60 px-2.5 py-1.5 text-xs">
                      <div>
                        <Badge variant={event.event_type === "line_cross" ? "warning" : event.event_type === "dwell" ? "accent" : "default"}>
                          {event.event_type}
                        </Badge>
                        <p className="mt-1 text-muted-foreground">
                          {event.zone_name} · {event.label} #{event.track_id} · {event.timestamp_ms} ms
                          {event.dwell_ms != null ? ` · dwell ${(event.dwell_ms / 1000).toFixed(2)} s` : ""}
                          {event.direction ? ` · ${event.direction}` : ""}
                          {event.reason ? ` · ${event.reason}` : ""}
                        </p>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">No zone or tripwire events yet.</p>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <ShieldAlert className="h-4 w-4 text-warning" aria-hidden />
                Honest limits
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-xs text-muted-foreground">
              <p>Unknown objects may be missed or mislabeled; COCO classes do not cover everything.</p>
              <p>Occlusion, motion blur, poor lighting, tiny objects and low thresholds produce misses or false positives.</p>
              <p>Track IDs are anonymous, session-local and may change after occlusion, loss or restart. They are not person identities.</p>
              <p>Count accuracy degrades with detector/tracker failures; zone counts avoid duplicate crossings with hysteresis and cooldown.</p>
              <p>
                Phone camera over LAN requires HTTPS for browser camera permission. localhost is a secure context on the
                computer only; a phone using a LAN IP needs the local HTTPS profile in the README.
              </p>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
