"use client";

import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { apiFetch, wsBaseUrl } from "@/lib/api";
import { capabilitiesSchema } from "@/lib/schemas";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Alert } from "@/components/ui/alert";

export default function SettingsPage() {
  const capabilities = useQuery({
    queryKey: ["capabilities"],
    queryFn: async () => capabilitiesSchema.parse(await apiFetch("/api/v1/capabilities")),
  });
  const ready = useQuery({
    queryKey: ["health", "ready"],
    queryFn: async () => {
      const response = await fetch("/health/ready");
      return (await response.json()) as {
        status: string;
        database: { ok: boolean; error?: string };
        redis: { ok: boolean; error?: string };
        demo_mode: boolean;
      };
    },
    refetchInterval: 10000,
  });
  const caps = capabilities.data;
  const limits = caps?.limits ?? {};
  const limitRows: Array<[string, string]> = [
    ["Max active live sessions", String(limits.max_live_sessions ?? "—")],
    ["Frame queue length per session", String(limits.frame_queue_size ?? "—")],
    ["Max encoded frame bytes", String(limits.max_frame_bytes ?? "—")],
    ["Max decoded frame dimensions", `${String(limits.max_frame_width ?? "—")} × ${String(limits.max_frame_height ?? "—")}`],
    ["Target submit FPS", String(limits.target_submit_fps ?? "—")],
    ["Live idle timeout", `${String(limits.live_idle_timeout_seconds ?? "—")} s`],
    ["Max upload bytes", String(limits.max_upload_bytes ?? "—")],
    ["Max video duration", `${String(limits.max_video_duration_seconds ?? "—")} s`],
    ["Max video dimensions", `${String(limits.max_video_width ?? "—")} × ${String(limits.max_video_height ?? "—")}`],
    ["Max concurrent offline jobs", String(limits.max_offline_jobs ?? "—")],
    ["Live event retention", `${String(limits.event_retention_days ?? "—")} days`],
    ["Media & artifact retention", `${String(limits.media_retention_hours ?? "—")} hours`],
  ];

  return (
    <div className="space-y-5">
      <PageHeader
        title="Settings & diagnostics"
        description="Privacy, retention, capacity limits and service diagnostics. Configuration is validated from environment variables on startup."
      />

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Service health</CardTitle>
            <CardDescription>Readiness distinguishes database and Redis dependencies.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            <div className="flex items-center justify-between">
              <span>API readiness</span>
              <Badge variant={ready.data?.status === "ready" ? "success" : "warning"}>
                {ready.isError ? "unreachable" : ready.data?.status ?? "checking…"}
              </Badge>
            </div>
            <div className="flex items-center justify-between">
              <span>PostgreSQL</span>
              <Badge variant={ready.data?.database.ok ? "success" : "destructive"}>
                {ready.data?.database.ok ? "ok" : ready.data?.database.error ?? "down"}
              </Badge>
            </div>
            <div className="flex items-center justify-between">
              <span>Redis (jobs / outbox)</span>
              <Badge variant={ready.data?.redis.ok ? "success" : "warning"}>
                {ready.data?.redis.ok ? "ok" : ready.data?.redis.error ?? "degraded"}
              </Badge>
            </div>
            <div className="flex items-center justify-between">
              <span>Demo mode</span>
              <Badge variant={caps?.runtime.demo_mode ? "warning" : "secondary"}>
                {caps?.runtime.demo_mode ? "enabled" : "disabled"}
              </Badge>
            </div>
            <p className="break-all text-xs text-muted-foreground">WebSocket base: {wsBaseUrl()}</p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Privacy &amp; retention defaults</CardTitle>
            <CardDescription>Local-first guarantees and configurable retention.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2 text-sm text-muted-foreground">
            <p>No microphone access. Camera frames are sent only after an explicit Start action.</p>
            <p>Live sessions store metadata events and aggregates — never raw frames or video.</p>
            <p>Uploaded videos are stored under opaque keys in private local storage with restrictive permissions.</p>
            <p>Optional annotated exports are explicit opt-in and expire with the source video retention deadline.</p>
            <p>No face recognition, identity re-identification, demographic profiling, or cross-session track linking.</p>
            <p>No external telemetry by default; no remote inference service is called.</p>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Configured limits</CardTitle>
          <CardDescription>Values reported by <code className="rounded bg-muted px-1">/api/v1/capabilities</code>.</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid gap-x-8 gap-y-2 text-sm sm:grid-cols-2 xl:grid-cols-3">
            {limitRows.map(([label, value]) => (
              <div key={label} className="flex items-baseline justify-between gap-3 border-b border-border/50 py-1.5">
                <span className="text-muted-foreground">{label}</span>
                <span className="tabular-nums">{value}</span>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Licensing &amp; documentation</CardTitle>
          <CardDescription>Open-source profile and operational runbooks.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-2 text-sm text-muted-foreground">
          <p>
            Project license: <strong>AGPL-3.0-or-later</strong>. Ultralytics YOLO code and official weights are AGPL-3.0;
            ONNX exports remain subject to the same obligations. MediaPipe Tasks assets are Apache-2.0.
          </p>
          <p>
            See the repository <code className="rounded bg-muted px-1">docs/</code> directory for architecture, security,
            model licensing, benchmarks, runbooks and verification logs. Read the{" "}
            <Link href="/models" className="text-primary hover:underline">Models</Link> page for artifact status.
          </p>
        </CardContent>
      </Card>
      {ready.data && !ready.data.redis.ok ? (
        <Alert variant="warning">
          Redis is unreachable. Live inference still works, but offline jobs and benchmarks will stay queued until Redis and the Celery worker are running.
        </Alert>
      ) : null}
    </div>
  );
}
