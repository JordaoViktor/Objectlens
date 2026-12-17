"use client";

import Link from "next/link";
import { useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, FileVideo, Trash2, Upload } from "lucide-react";
import { z } from "zod";
import { apiFetch, apiJson } from "@/lib/api";
import {
  artifactSchema,
  capabilitiesSchema,
  jobSchema,
  videoSchema,
  type Artifact,
  type Video,
} from "@/lib/schemas";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Alert } from "@/components/ui/alert";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { formatBytes, formatDate, shortId } from "@/lib/utils";

const videoListSchema = z.object({ items: z.array(videoSchema), total: z.number().int() });
const jobListSchema = z.object({ items: z.array(jobSchema), total: z.number().int() });
const artifactListSchema = z.object({ items: z.array(artifactSchema) });

export default function VideosPage() {
  const queryClient = useQueryClient();
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [selectedVideo, setSelectedVideo] = useState<Video | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);
  const [modelId, setModelId] = useState("yolo11n");
  const [runtime, setRuntime] = useState("auto");
  const [mode, setMode] = useState("detect");
  const [annotated, setAnnotated] = useState(false);
  const [centerZone, setCenterZone] = useState(true);
  const [tripwire, setTripwire] = useState(true);
  const [samplingFps, setSamplingFps] = useState("8");
  const [artifactVideo, setArtifactVideo] = useState<string | null>(null);

  const capabilities = useQuery({
    queryKey: ["capabilities"],
    queryFn: async () => capabilitiesSchema.parse(await apiFetch("/api/v1/capabilities")),
  });
  const videos = useQuery({
    queryKey: ["videos"],
    queryFn: async () => videoListSchema.parse(await apiFetch("/api/v1/videos?limit=50")),
  });
  const jobs = useQuery({
    queryKey: ["jobs"],
    queryFn: async () => jobListSchema.parse(await apiFetch("/api/v1/jobs?limit=50")),
    refetchInterval: (query) => {
      const items = query.state.data?.items ?? [];
      return items.some((job) => job.status === "QUEUED" || job.status === "RUNNING") ? 1500 : 5000;
    },
  });
  const artifacts = useQuery({
    queryKey: ["artifacts", artifactVideo],
    queryFn: async () =>
      artifactListSchema.parse(await apiFetch(`/api/v1/videos/${artifactVideo}/artifacts`)),
    enabled: Boolean(artifactVideo),
    refetchInterval: artifactVideo ? 3000 : false,
  });

  const uploadMutation = useMutation({
    mutationFn: async (file: File) => {
      const form = new FormData();
      form.append("file", file);
      return videoSchema.parse(await apiFetch("/api/v1/videos", { method: "POST", body: form }));
    },
    onSuccess: (video) => {
      setSelectedVideo(video);
      setArtifactVideo(video.id);
      setUploadError(null);
      void queryClient.invalidateQueries({ queryKey: ["videos"] });
    },
    onError: (err: Error) => setUploadError(err.message),
    onSettled: () => {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = "";
    },
  });

  const createJobMutation = useMutation({
    mutationFn: async (video: Video) => {
      const zones = [
        ...(centerZone
          ? [{ kind: "zone", name: "Center zone", points: [[0.35, 0.2], [0.65, 0.2], [0.65, 0.8], [0.35, 0.8]] }]
          : []),
        ...(tripwire
          ? [{ kind: "tripwire", name: "Vertical tripwire", points: [[0.5, 0.1], [0.5, 0.9]], direction: "both" }]
          : []),
      ];
      const baseConfig = {
        confidence: 0.35,
        iou: 0.5,
        max_detections: 100,
        input_size: 640,
        mode,
        mirror: false,
        orientation: 0,
        target_fps: Number(samplingFps),
      };
      return jobSchema.parse(
        await apiJson(`/api/v1/videos/${video.id}/jobs`, "POST", {
          model_id: modelId,
          runtime,
          mode,
          config: baseConfig,
          zones,
          annotated_export: annotated,
        }),
      );
    },
    onSuccess: () => {
      setJobError(null);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
      void queryClient.invalidateQueries({ queryKey: ["sessions"] });
    },
    onError: (err: Error) => setJobError(err.message),
  });

  const cancelMutation = useMutation({
    mutationFn: async (jobId: string) => apiJson(`/api/v1/jobs/${jobId}/cancel`, "POST"),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["jobs"] }),
  });
  const deleteMutation = useMutation({
    mutationFn: async (videoId: string) => apiJson(`/api/v1/videos/${videoId}`, "DELETE"),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["videos"] });
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const demoEnabled = capabilities.data?.runtime.demo_mode;
  const models = capabilities.data?.models ?? [];

  return (
    <div className="space-y-5">
      <PageHeader
        title="Offline video analysis"
        description="Upload an authorized clip (MP4/MOV/WebM) within configured limits. Processing happens locally in the offline worker; metadata-only reports are produced by default."
      />

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Upload className="h-4 w-4 text-primary" aria-hidden />
              Upload a clip
            </CardTitle>
            <CardDescription>
              Max {formatBytes(Number(capabilities.data?.limits.max_upload_bytes ?? 0))} · max{" "}
              {String(capabilities.data?.limits.max_video_duration_seconds ?? "—")} s ·{" "}
              {String(capabilities.data?.limits.max_video_width ?? "—")}×
              {String(capabilities.data?.limits.max_video_height ?? "—")}. Stored privately under an opaque key; original
              filenames are not used in paths.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="space-y-1.5">
              <Label htmlFor="video-file">Video file</Label>
              <Input
                id="video-file"
                ref={fileRef}
                type="file"
                accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (!file) return;
                  setUploading(true);
                  setUploadError(null);
                  uploadMutation.mutate(file);
                }}
                disabled={uploading}
              />
            </div>
            {uploading ? <p className="text-sm text-muted-foreground">Uploading and verifying media with ffprobe…</p> : null}
            {uploadError ? <Alert variant="warning">{uploadError}</Alert> : null}
            <p className="text-xs text-muted-foreground">
              Default retention: {String(capabilities.data?.limits.media_retention_hours ?? "—")} hours. You can delete a
              video and all dependent artifacts at any time.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Analyze a ready video</CardTitle>
            <CardDescription>
              Creates an offline job, outbox record and session snapshot in one transaction. Requires the Celery worker.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="space-y-1.5">
              <Label htmlFor="job-video">Video</Label>
              <Select
                id="job-video"
                value={selectedVideo?.id ?? ""}
                onChange={(event) => {
                  const found = videos.data?.items.find((video) => video.id === event.target.value) ?? null;
                  setSelectedVideo(found);
                  setArtifactVideo(found?.id ?? null);
                }}
              >
                <option value="">Select a ready video…</option>
                {videos.data?.items.map((video) => (
                  <option key={video.id} value={video.id}>
                    {shortId(video.id)} · {video.duration_seconds?.toFixed(1)}s ·{" "}
                    {video.width}×{video.height}
                  </option>
                ))}
              </Select>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="job-model">Model</Label>
                <Select id="job-model" value={modelId} onChange={(event) => setModelId(event.target.value)}>
                  {models
                    .filter((model) => model.family !== "fake" || demoEnabled)
                    .map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.id}
                      </option>
                    ))}
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="job-runtime">Runtime</Label>
                <Select id="job-runtime" value={runtime} onChange={(event) => setRuntime(event.target.value)}>
                  <option value="auto">auto</option>
                  <option value="pytorch">pytorch</option>
                  <option value="onnx">onnx (CPU)</option>
                  <option value="onnx-coreml">onnx (CoreML)</option>
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="job-mode">Mode</Label>
                <Select id="job-mode" value={mode} onChange={(event) => setMode(event.target.value)}>
                  <option value="detect">detect</option>
                  <option value="pose">pose</option>
                  <option value="hands">hands</option>
                  <option value="pose+hands">pose + hands</option>
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="job-fps">Sampling FPS</Label>
                <Input
                  id="job-fps"
                  type="number"
                  min={1}
                  max={30}
                  value={samplingFps}
                  onChange={(event) => setSamplingFps(event.target.value)}
                />
              </div>
            </div>
            <div className="flex flex-wrap gap-4 text-sm">
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={centerZone} onChange={(event) => setCenterZone(event.target.checked)} />
                Center zone
              </label>
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={tripwire} onChange={(event) => setTripwire(event.target.checked)} />
                Vertical tripwire (x=0.5)
              </label>
              <label className="flex items-center gap-2">
                <Switch checked={annotated} onCheckedChange={setAnnotated} label="Annotated export" />
                Optional annotated MP4 (explicit opt-in)
              </label>
            </div>
            {jobError ? <Alert variant="error">{jobError}</Alert> : null}
            <Button
              disabled={!selectedVideo || createJobMutation.isPending}
              onClick={() => selectedVideo && createJobMutation.mutate(selectedVideo)}
            >
              <FileVideo className="h-4 w-4" aria-hidden />
              {createJobMutation.isPending ? "Queueing…" : "Queue analysis job"}
            </Button>
            {selectedVideo && demoEnabled && modelId === "demo-synthetic" ? (
              <p className="text-xs text-warning">
                Demo model selected: deterministic color-blob detector for synthetic scenes (adds center zone and tripwire
                matching the synthetic fixture). Never used for quality claims.
              </p>
            ) : null}
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Videos</CardTitle>
            <CardDescription>Private local storage with retention deadline</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            {videos.data?.items.map((video) => (
              <div key={video.id} className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-border/70 px-3 py-2">
                <div className="min-w-0">
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedVideo(video);
                      setArtifactVideo(video.id);
                    }}
                    className="font-mono text-xs hover:text-primary"
                  >
                    {shortId(video.id)}
                  </button>
                  <p className="text-xs text-muted-foreground">
                    {formatBytes(video.size_bytes)} · {video.duration_seconds?.toFixed(1)}s · {video.width}×{video.height} ·{" "}
                    {video.fps?.toFixed(1)} fps · expires {formatDate(video.retention_deadline)}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant={video.status === "READY" ? "success" : "secondary"}>{video.status}</Badge>
                  <Button
                    variant="ghost"
                    size="sm"
                    aria-label="Select artifacts for this video"
                    onClick={() => setArtifactVideo(video.id)}
                  >
                    Artifacts
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    aria-label="Delete video and dependent artifacts"
                    onClick={() => {
                      if (window.confirm("Delete this video, its jobs, events and artifacts?")) {
                        deleteMutation.mutate(video.id);
                      }
                    }}
                  >
                    <Trash2 className="h-4 w-4" aria-hidden />
                  </Button>
                </div>
              </div>
            ))}
            {!videos.data?.items.length ? (
              <p className="text-sm text-muted-foreground">
                No videos yet. A synthetic authorized fixture is available at{" "}
                <code className="rounded bg-muted px-1">datasets/fixtures/synthetic-demo.mp4</code>.
              </p>
            ) : null}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Jobs &amp; artifacts</CardTitle>
            <CardDescription>Monotonic progress, cancellation, reports and optional annotated export</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {jobs.data?.items.map((job) => (
              <div key={job.id} className="rounded-md border border-border/70 px-3 py-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <p className="font-mono text-xs">{shortId(job.id)}</p>
                    <p className="text-xs text-muted-foreground">
                      {job.status} · attempt {job.attempt} · {job.config.model_id as string} · progress{" "}
                      {job.progress.toFixed(1)}%
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    {job.session_id ? (
                      <Button asChild variant="ghost" size="sm">
                        <Link href={`/sessions/${job.session_id}`}>Session</Link>
                      </Button>
                    ) : null}
                    {job.status === "QUEUED" || job.status === "RUNNING" ? (
                      <Button size="sm" variant="outline" onClick={() => cancelMutation.mutate(job.id)}>
                        Cancel
                      </Button>
                    ) : null}
                    <Badge
                      variant={
                        job.status === "SUCCEEDED"
                          ? "success"
                          : job.status === "FAILED"
                            ? "destructive"
                            : job.status === "CANCELED"
                              ? "warning"
                              : "secondary"
                      }
                    >
                      {job.status}
                    </Badge>
                  </div>
                </div>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-muted">
                  <div className="h-full rounded-full bg-primary transition-all" style={{ width: `${Math.max(2, job.progress)}%` }} />
                </div>
                {job.error_message ? (
                  <p className="mt-1 text-xs text-destructive">
                    {job.error_code}: {job.error_message}
                  </p>
                ) : null}
                <div className="mt-2">
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => setArtifactVideo(job.video_id)}
                  >
                    View artifacts for video
                  </Button>
                </div>
              </div>
            ))}
            {!jobs.data?.items.length ? <p className="text-sm text-muted-foreground">No jobs queued yet.</p> : null}

            {artifactVideo ? (
              <div className="rounded-md border border-border/70 p-3">
                <p className="text-sm font-medium">Artifacts for {shortId(artifactVideo)}</p>
                {artifacts.data?.items.length ? (
                  <div className="mt-2 space-y-2">
                    {artifacts.data.items.map((artifact: Artifact) => (
                      <div key={artifact.id} className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <div>
                          <span className="font-medium">{artifact.kind}</span>{" "}
                          <span className="text-muted-foreground">
                            ({artifact.format}, {formatBytes(artifact.size_bytes)}, expires{" "}
                            {formatDate(artifact.expires_at)})
                          </span>
                        </div>
                        <Button asChild variant="outline" size="sm">
                          <a href={artifact.download_url} target="_blank" rel="noreferrer">
                            <Download className="h-3.5 w-3.5" aria-hidden />
                            Download
                          </a>
                        </Button>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="mt-1 text-xs text-muted-foreground">No artifacts for this video yet.</p>
                )}
              </div>
            ) : null}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
