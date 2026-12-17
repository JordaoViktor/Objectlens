"use client";

import { useCallback, useEffect, useRef } from "react";
import {
  HAND_CONNECTIONS,
  POSE_CONNECTIONS,
  computeContentRect,
  normalizedBoxToRect,
  normalizedPointToCanvas,
  pointerToNormalized,
  type NormalizedPoint,
  type Rect,
} from "@/lib/overlay";
import type { DetectionMessage, LandmarksMessage, Zone } from "@/lib/schemas";

export interface OverlayState {
  width: number;
  height: number;
  updatedAt: number;
  detections: DetectionMessage["detections"];
  landmarks: LandmarksMessage["sets"];
  gestures: LandmarksMessage["gestures"];
  exercise: LandmarksMessage["exercise"] | null;
  zones: Zone[];
  mirror: boolean;
  showZones: boolean;
  showLabels: boolean;
  draftPoints: NormalizedPoint[];
}

const CLASS_COLORS = [
  "#2dd4bf",
  "#38bdf8",
  "#f59e0b",
  "#f472b6",
  "#a78bfa",
  "#4ade80",
  "#fb7185",
  "#facc15",
];

function classColor(classId: number): string {
  return CLASS_COLORS[classId % CLASS_COLORS.length] ?? "#2dd4bf";
}

interface VisionCanvasProps {
  stageRef: React.RefObject<HTMLDivElement | null>;
  stateRef: React.MutableRefObject<OverlayState>;
  onPointerNormalized?: (point: NormalizedPoint | null) => void;
  className?: string;
  ariaLabel?: string;
}

export function VisionCanvas({ stageRef, stateRef, onPointerNormalized, className, ariaLabel }: VisionCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const contentRectRef = useRef<Rect>({ x: 0, y: 0, width: 0, height: 0 });
  const cssSizeRef = useRef({ width: 0, height: 0 });

  useEffect(() => {
    const canvas = canvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return;
    let raf = 0;
    let disposed = false;

    const resize = () => {
      const rect = stage.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      cssSizeRef.current = { width: rect.width, height: rect.height };
      canvas.width = Math.max(1, Math.round(rect.width * dpr));
      canvas.height = Math.max(1, Math.round(rect.height * dpr));
      canvas.style.width = `${rect.width}px`;
      canvas.style.height = `${rect.height}px`;
    };

    const observer = new ResizeObserver(resize);
    observer.observe(stage);
    resize();

    const render = () => {
      if (disposed) return;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        const { width: cssW, height: cssH } = cssSizeRef.current;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, cssW, cssH);
        const state = stateRef.current;
        const contentRect = computeContentRect(state.width, state.height, cssW, cssH);
        contentRectRef.current = contentRect;

        // Zones and tripwires are drawn even when detection data is stale.
        if (state.showZones && contentRect.width > 0) {
          for (const zone of state.zones) {
            if (!zone.active || zone.points.length === 0) continue;
            ctx.save();
            if (zone.kind === "zone") {
              ctx.beginPath();
              zone.points.forEach((point, index) => {
                const [x, y] = normalizedPointToCanvas(
                  [point[0] ?? 0, point[1] ?? 0],
                  contentRect,
                  state.mirror,
                );
                if (index === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
              });
              ctx.closePath();
              ctx.fillStyle = "rgba(45, 212, 191, 0.10)";
              ctx.strokeStyle = "#2dd4bf";
              ctx.lineWidth = 1.5;
              ctx.fill();
              ctx.stroke();
              const first = zone.points[0];
              if (first) {
                const [lx, ly] = normalizedPointToCanvas([first[0] ?? 0, first[1] ?? 0], contentRect, state.mirror);
                ctx.font = "600 11px ui-sans-serif, system-ui";
                const labelWidth = ctx.measureText(zone.name).width;
                ctx.fillStyle = "rgba(5, 12, 20, 0.78)";
                ctx.fillRect(lx, Math.max(0, ly - 18), labelWidth + 10, 16);
                ctx.fillStyle = "#99f6e4";
                ctx.fillText(zone.name, lx + 5, Math.max(11, ly - 6));
              }
            } else if (zone.points.length >= 2) {
              const p1 = zone.points[0]!;
              const p2 = zone.points[1]!;
              const [x1, y1] = normalizedPointToCanvas([p1[0] ?? 0, p1[1] ?? 0], contentRect, state.mirror);
              const [x2, y2] = normalizedPointToCanvas([p2[0] ?? 0, p2[1] ?? 0], contentRect, state.mirror);
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.strokeStyle = "#f59e0b";
              ctx.lineWidth = 2;
              ctx.setLineDash([6, 4]);
              ctx.stroke();
              ctx.setLineDash([]);
              ctx.fillStyle = "#fbbf24";
              ctx.beginPath();
              ctx.arc(x1, y1, 3, 0, Math.PI * 2);
              ctx.arc(x2, y2, 3, 0, Math.PI * 2);
              ctx.fill();
              ctx.font = "600 11px ui-sans-serif, system-ui";
              ctx.fillStyle = "rgba(5, 12, 20, 0.78)";
              const labelWidth = ctx.measureText(zone.name).width;
              const midX = (x1 + x2) / 2;
              const midY = (y1 + y2) / 2;
              ctx.fillRect(midX - labelWidth / 2 - 5, midY - 18, labelWidth + 10, 16);
              ctx.fillStyle = "#fde68a";
              ctx.fillText(zone.name, midX - labelWidth / 2, midY - 6);
            }
            ctx.restore();
          }
        }

        // Draft zone editing points.
        if (state.draftPoints.length > 0 && contentRect.width > 0) {
          ctx.save();
          ctx.strokeStyle = "#f472b6";
          ctx.fillStyle = "#f472b6";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          state.draftPoints.forEach((point, index) => {
            const [x, y] = normalizedPointToCanvas(point, contentRect, state.mirror);
            if (index === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          if (state.draftPoints.length > 2) {
            const [fx, fy] = normalizedPointToCanvas(state.draftPoints[0]!, contentRect, state.mirror);
            ctx.lineTo(fx, fy);
          }
          ctx.stroke();
          state.draftPoints.forEach((point) => {
            const [x, y] = normalizedPointToCanvas(point, contentRect, state.mirror);
            ctx.beginPath();
            ctx.arc(x, y, 4, 0, Math.PI * 2);
            ctx.fill();
          });
          ctx.restore();
        }

        const stale = Date.now() - state.updatedAt > 1500;
        if (!stale && contentRect.width > 0) {
          // Detections.
          for (const det of state.detections) {
            if (state.exercise) {
              // Combined/pose mode still renders detections.
            }
            const box = normalizedBoxToRect(det.bbox, contentRect, state.mirror);
            const color = classColor(det.class_id);
            ctx.save();
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            ctx.strokeRect(box.x, box.y, box.width, box.height);
            ctx.fillStyle = `${color}18`;
            ctx.fillRect(box.x, box.y, box.width, box.height);
            if (state.showLabels) {
              const text = `${det.label} ${(det.confidence * 100).toFixed(0)}%${det.track_id ? ` #${det.track_id}` : ""}`;
              ctx.font = "600 11px ui-sans-serif, system-ui";
              const textWidth = ctx.measureText(text).width;
              const labelY = Math.max(0, box.y - 17);
              ctx.fillStyle = "rgba(5, 12, 20, 0.82)";
              ctx.fillRect(box.x, labelY, textWidth + 10, 16);
              ctx.fillStyle = color;
              ctx.fillText(text, box.x + 5, labelY + 12);
            }
            ctx.restore();
          }

          // Landmarks.
          for (const set of state.landmarks) {
            const connections = set.kind === "pose" ? POSE_CONNECTIONS : HAND_CONNECTIONS;
            ctx.save();
            ctx.strokeStyle = set.kind === "pose" ? "#38bdf8" : "#f472b6";
            ctx.fillStyle = set.kind === "pose" ? "#bae6fd" : "#fbcfe8";
            ctx.lineWidth = 2;
            for (const [a, b] of connections) {
              const pa = set.landmarks[a];
              const pb = set.landmarks[b];
              if (!pa || !pb) continue;
              if ((pa.visibility ?? 1) < 0.35 || (pb.visibility ?? 1) < 0.35) continue;
              const [x1, y1] = normalizedPointToCanvas([pa.x, pa.y], contentRect, state.mirror);
              const [x2, y2] = normalizedPointToCanvas([pb.x, pb.y], contentRect, state.mirror);
              ctx.beginPath();
              ctx.moveTo(x1, y1);
              ctx.lineTo(x2, y2);
              ctx.stroke();
            }
            set.landmarks.forEach((lm, index) => {
              if ((lm.visibility ?? 1) < 0.35) return;
              const [x, y] = normalizedPointToCanvas([lm.x, lm.y], contentRect, state.mirror);
              ctx.beginPath();
              ctx.arc(x, y, set.kind === "pose" ? 2.4 : 2.8, 0, Math.PI * 2);
              ctx.fill();
              if (set.kind === "hand" && index === 0) {
                ctx.fillStyle = "rgba(5, 12, 20, 0.8)";
                ctx.fillRect(x + 6, y - 16, 96, 16);
                ctx.fillStyle = "#fbcfe8";
                ctx.font = "600 10px ui-sans-serif, system-ui";
                ctx.fillText(`${set.handedness ?? "Hand"} · ${set.label ?? "hand"}`, x + 10, y - 4);
              }
            });
            ctx.restore();
          }
        }
      }
      raf = requestAnimationFrame(render);
    };
    raf = requestAnimationFrame(render);

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      observer.disconnect();
    };
  }, [stageRef, stateRef]);

  const handleClick = useCallback(
    (event: React.MouseEvent<HTMLCanvasElement>) => {
      if (!onPointerNormalized) return;
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const point = pointerToNormalized(
        event.clientX,
        event.clientY,
        { left: rect.left, top: rect.top, width: rect.width, height: rect.height },
        contentRectRef.current,
        stateRef.current.mirror,
      );
      onPointerNormalized(point);
    },
    [onPointerNormalized, stateRef],
  );

  return (
    <canvas
      ref={canvasRef}
      onClick={handleClick}
      aria-label={ariaLabel || "Detection overlay canvas"}
      className={className}
    />
  );
}
