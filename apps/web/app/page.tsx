"use client";

import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { Activity, ArrowRight, Camera, Video, Zap } from "lucide-react";
import { apiFetch } from "@/lib/api";
import {
  benchmarkListSchema,
  capabilitiesSchema,
  sessionListSchema,
  videoSchema,
  jobSchema,
} from "@/lib/schemas";
import { z } from "zod";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { formatBytes, formatDate, shortId } from "@/lib/utils";

const videoListSchema = z.object({
  items: z.array(videoSchema),
  total: z.number().int(),
});
const jobListSchema = z.object({
  items: z.array(jobSchema),
  total: z.number().int(),
});

export default function OverviewPage() {
  const capabilities = useQuery({
    queryKey: ["capabilities"],
    queryFn: async () => capabilitiesSchema.parse(await apiFetch("/api/v1/capabilities")),
  });
  const sessions = useQuery({
    queryKey: ["sessions", "recent"],
    queryFn: async () => sessionListSchema.parse(await apiFetch("/api/v1/sessions?limit=6")),
    refetchInterval: 5000,
  });
  const videos = useQuery({
    queryKey: ["videos", "recent"],
    queryFn: async () => videoListSchema.parse(await apiFetch("/api/v1/videos?limit=5")),
  });
  const jobs = useQuery({
    queryKey: ["jobs", "recent"],
    queryFn: async () => jobListSchema.parse(await apiFetch("/api/v1/jobs?limit=5")),
    refetchInterval: jobsRefetchInterval,
  });
  const benchmarks = useQuery({
    queryKey: ["benchmarks", "recent"],
    queryFn: async () => benchmarkListSchema.parse(await apiFetch("/api/v1/benchmarks?limit=3")),
  });
  function jobsRefetchInterval(): number {
    return 3000;
  }

  const activeSessions = sessions.data?.items.filter((s) => s.status === "ACTIVE").length ?? 0;
  const verifiedModels =
    capabilities.data?.models.filter((m) =>
      Object.values(m.runtimes).some((runtime) => runtime.verified),
    ).length ?? 0;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Overview"
        description="Local-first object detection, session-scoped tracking, zone analytics and offline video jobs. No footage leaves this machine."
        actions={
          <>
            <Button asChild variant="outline" size="sm">
              <Link href="/videos">
                <Video className="h-4 w-4" aria-hidden />
                Analyze a video
              </Link>
            </Button>
            <Button asChild size="sm">
              <Link href="/live">
                <Camera className="h-4 w-4" aria-hidden />
                Open live camera
              </Link>
            </Button>
          </>
        }
      />

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Active live sessions</CardDescription>
            <CardTitle className="text-2xl tabular-nums">{activeSessions}</CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Capacity: {String(capabilities.data?.limits.max_live_sessions ?? "—")} concurrent sessions
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Verified models</CardDescription>
            <CardTitle className="text-2xl tabular-nums">{verifiedModels}</CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Checksum-verified artifacts from the approved manifest
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Uploaded videos</CardDescription>
            <CardTitle className="text-2xl tabular-nums">{videos.data?.total ?? 0}</CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Retention: {String(capabilities.data?.limits.media_retention_hours ?? "—")} h by default
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Runtime profile</CardDescription>
            <CardTitle className="text-lg">
              {capabilities.data?.runtime.pytorch.mps
                ? "PyTorch MPS"
                : capabilities.data?.runtime.pytorch.available
                  ? "PyTorch CPU"
                  : "Runtime unavailable"}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            ONNX providers: {capabilities.data?.runtime.onnxruntime_providers.join(", ") || "—"}
          </CardContent>
        </Card>
      </div>

      {capabilities.data?.runtime.demo_mode ? (
        <div className="rounded-lg border border-warning/40 bg-warning/10 px-4 py-3 text-sm">
          Demo mode is enabled on the API. Synthetic demo sessions use a deterministic fake detector
          and are never used for quality claims.
        </div>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle>Recent sessions</CardTitle>
              <CardDescription>Live, demo and offline analysis sessions</CardDescription>
            </div>
            <Link href="/sessions" className="text-xs text-primary hover:underline">
              View all
            </Link>
          </CardHeader>
          <CardContent className="space-y-2">
            {sessions.isError ? (
              <p className="text-sm text-destructive">Unable to load sessions.</p>
            ) : sessions.data?.items.length ? (
              sessions.data.items.map((session) => (
                <div
                  key={session.id}
                  className="flex items-center justify-between gap-3 rounded-md border border-border/70 px-3 py-2"
                >
                  <div className="min-w-0">
                    <Link href={`/sessions/${session.id}`} className="truncate text-sm font-medium hover:text-primary">
                      {session.name}
                    </Link>
                    <p className="text-xs text-muted-foreground">
                      {session.source_type} · {session.model_id} · {formatDate(session.created_at)}
                    </p>
                  </div>
                  <Badge
                    variant={
                      session.status === "ACTIVE"
                        ? "success"
                        : session.status === "ERROR"
                          ? "destructive"
                          : "secondary"
                    }
                  >
                    {session.status}
                  </Badge>
                </div>
              ))
            ) : (
              <p className="text-sm text-muted-foreground">No sessions yet. Start with the live camera page.</p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Recent video jobs</CardTitle>
            <CardDescription>Private uploads analyzed by the offline worker</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            {jobs.data?.items.length ? (
              jobs.data.items.map((job) => (
                <div key={job.id} className="flex items-center justify-between gap-3 rounded-md border border-border/70 px-3 py-2">
                  <div className="min-w-0">
                    <p className="truncate font-mono text-xs">{shortId(job.id)}</p>
                    <p className="text-xs text-muted-foreground">
                      {job.status} · progress {job.progress.toFixed(0)}% · attempt {job.attempt}
                    </p>
                  </div>
                  <Badge variant={job.status === "SUCCEEDED" ? "success" : job.status === "FAILED" ? "destructive" : "secondary"}>
                    {job.status}
                  </Badge>
                </div>
              ))
            ) : (
              <p className="text-sm text-muted-foreground">No offline jobs yet.</p>
            )}
            {videos.data?.items.length ? (
              <p className="pt-2 text-xs text-muted-foreground">
                Latest video: {formatBytes(videos.data.items[0]?.size_bytes)} · retention until{" "}
                {formatDate(videos.data.items[0]?.retention_deadline)}
              </p>
            ) : null}
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle>Latest measured benchmarks</CardTitle>
              <CardDescription>Actual local measurements — hardware and model hash recorded per run</CardDescription>
            </div>
            <Link href="/benchmarks" className="inline-flex items-center gap-1 text-xs text-primary hover:underline">
              Benchmarks <ArrowRight className="h-3 w-3" aria-hidden />
            </Link>
          </CardHeader>
          <CardContent>
            {benchmarks.data?.items.length ? (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {benchmarks.data.items.map((run) => {
                  const metrics = run.metrics as {
                    runs?: Array<{ runtime_requested: string; detector_call: { mean_ms: number; throughput_fps: number } }>;
                  };
                  const first = metrics.runs?.[0];
                  return (
                    <Link
                      key={run.id}
                      href="/benchmarks"
                      className="rounded-md border border-border/70 p-3 transition-colors hover:border-primary/40"
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-medium">{run.model_id}</span>
                        <Badge variant={run.status === "SUCCEEDED" ? "success" : "secondary"}>{run.status}</Badge>
                      </div>
                      <p className="mt-1 text-xs text-muted-foreground">
                        {run.runtime} · {first ? `${first.detector_call.mean_ms} ms mean · ${first.detector_call.throughput_fps} FPS` : formatDate(run.created_at)}
                      </p>
                    </Link>
                  );
                })}
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">
                No benchmark runs yet. Run <code className="rounded bg-muted px-1">make benchmark</code> or start one from the
                Benchmarks page.
              </p>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Zap className="h-4 w-4 text-warning" aria-hidden />
            Try it without a camera
          </CardTitle>
          <CardDescription>
            Start the API in demo mode to stream a synthetic scene through the real WebSocket pipeline with a clearly
            labeled deterministic fake detector.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-wrap gap-2 text-sm">
          <code className="rounded bg-muted px-2 py-1">make demo</code>
          <span className="text-muted-foreground">then open</span>
          <Link href="/live" className="text-primary hover:underline">
            /live
          </Link>
          <span className="text-muted-foreground">and choose “Simulated demo scene”.</span>
        </CardContent>
      </Card>

      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <Activity className="h-3.5 w-3.5" aria-hidden />
        <span>
          Project license profile: AGPL-3.0-or-later (Ultralytics YOLO weights/code are AGPL-3.0). See Models and docs for
          third-party notices.
        </span>
      </div>
    </div>
  );
}
