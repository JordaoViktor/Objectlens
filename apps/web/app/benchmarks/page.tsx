"use client";

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FlaskConical, Play } from "lucide-react";
import { apiFetch, apiJson } from "@/lib/api";
import { benchmarkListSchema, benchmarkSchema, capabilitiesSchema } from "@/lib/schemas";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { Badge } from "@/components/ui/badge";
import { Alert } from "@/components/ui/alert";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { formatDate, shortId } from "@/lib/utils";

interface RunMetrics {
  runtime_requested?: string;
  runtime_actual?: string;
  device_actual?: string;
  cold_start_ms?: number;
  outputs_last_frame?: number;
  labels_last_frame?: string[];
  fallback_reason?: string | null;
  weights_sha256?: string;
  detector_call?: {
    mean_ms: number;
    p50_ms: number;
    p95_ms: number;
    p99_ms: number;
    throughput_fps: number;
  };
  pipeline_call?: { mean_ms: number; p95_ms: number };
}

interface Report {
  environment?: Record<string, unknown>;
  config?: Record<string, unknown>;
  fixture?: Record<string, unknown>;
  runs?: RunMetrics[];
  parity?: {
    passed: boolean;
    method: string;
    comparisons: Record<
      string,
      {
        class_agreement: number;
        mean_iou: number | null;
        max_confidence_diff: number | null;
        matched_count: number;
        reference_count: number;
        candidate_count: number;
        passed: boolean;
      }
    >;
  } | null;
  limitations?: string[];
}

export default function BenchmarksPage() {
  const queryClient = useQueryClient();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [modelId, setModelId] = useState("yolo11n");
  const [pytorch, setPytorch] = useState(true);
  const [onnx, setOnnx] = useState(true);
  const [coreml, setCoreml] = useState(false);
  const [device, setDevice] = useState("auto");
  const [frames, setFrames] = useState("30");
  const [warmup, setWarmup] = useState("5");
  const [error, setError] = useState<string | null>(null);

  const capabilities = useQuery({
    queryKey: ["capabilities"],
    queryFn: async () => capabilitiesSchema.parse(await apiFetch("/api/v1/capabilities")),
  });
  const benchmarks = useQuery({
    queryKey: ["benchmarks"],
    queryFn: async () => benchmarkListSchema.parse(await apiFetch("/api/v1/benchmarks?limit=50")),
    refetchInterval: (query) => {
      const items = query.state.data?.items ?? [];
      return items.some((item) => item.status === "QUEUED" || item.status === "RUNNING") ? 1500 : 10000;
    },
  });

  const createMutation = useMutation({
    mutationFn: async () => {
      const runtimes = [
        ...(pytorch ? ["pytorch"] : []),
        ...(onnx ? ["onnx"] : []),
        ...(coreml ? ["onnx-coreml"] : []),
      ];
      if (runtimes.length === 0) throw new Error("Select at least one runtime");
      return benchmarkSchema.parse(
        await apiJson("/api/v1/benchmarks", "POST", {
          model_id: modelId,
          runtimes,
          device,
          frames: Number(frames),
          warmup: Number(warmup),
        }),
      );
    },
    onSuccess: (run) => {
      setSelectedId(run.id);
      setError(null);
      void queryClient.invalidateQueries({ queryKey: ["benchmarks"] });
    },
    onError: (err: Error) => setError(err.message),
  });

  const items = useMemo(() => benchmarks.data?.items ?? [], [benchmarks.data]);
  const selected = useMemo(
    () => items.find((item) => item.id === selectedId) ?? items[0],
    [items, selectedId],
  );
  const report = (selected?.metrics ?? {}) as Report;
  const onnxAvailable = capabilities.data?.runtime.onnxruntime_providers.includes("CPUExecutionProvider");
  const coremlAvailable = capabilities.data?.runtime.onnx_coreml_available;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Benchmarks"
        description="Measured latency, throughput and runtime parity on a fixed fixture. Reports record hardware, model hash, config, warmup and iterations — never fabricated numbers."
      />

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <FlaskConical className="h-4 w-4 text-primary" aria-hidden />
            Start a local benchmark suite
          </CardTitle>
          <CardDescription>
            Requires Redis and a running Celery worker (<code className="rounded bg-muted px-1">make worker</code>). Results appear when the
            worker finishes.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="space-y-1.5">
              <Label htmlFor="bench-model">Model</Label>
              <Select id="bench-model" value={modelId} onChange={(event) => setModelId(event.target.value)}>
                {capabilities.data?.models
                  .filter((model) => model.family !== "fake")
                  .map((model) => (
                    <option key={model.id} value={model.id}>
                      {model.id}
                    </option>
                  ))}
              </Select>
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="bench-device">Device preference</Label>
              <Select id="bench-device" value={device} onChange={(event) => setDevice(event.target.value)}>
                <option value="auto">auto</option>
                <option value="mps">mps (PyTorch)</option>
                <option value="cpu">cpu</option>
              </Select>
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="bench-frames">Timed iterations</Label>
              <Input id="bench-frames" type="number" min={1} max={1000} value={frames} onChange={(event) => setFrames(event.target.value)} />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="bench-warmup">Warmup iterations</Label>
              <Input id="bench-warmup" type="number" min={0} max={100} value={warmup} onChange={(event) => setWarmup(event.target.value)} />
            </div>
          </div>
          <fieldset className="flex flex-wrap gap-4 text-sm">
            <legend className="mb-1 text-xs font-medium text-muted-foreground">Runtimes to compare</legend>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={pytorch} onChange={(event) => setPytorch(event.target.checked)} />
              PyTorch {capabilities.data?.runtime.pytorch.mps ? "(MPS verified)" : "(CPU)"}
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={onnx} onChange={(event) => setOnnx(event.target.checked)} />
              ONNX Runtime CPU {onnxAvailable === false ? "(provider unavailable)" : ""}
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={coreml} onChange={(event) => setCoreml(event.target.checked)} />
              ONNX Runtime CoreML {coremlAvailable ? "(provider detected)" : "(unavailable)"}
            </label>
          </fieldset>
          {error ? <Alert variant="error">{error}</Alert> : null}
          <div className="flex flex-wrap items-center gap-3">
            <Button onClick={() => createMutation.mutate()} disabled={createMutation.isPending}>
              <Play className="h-4 w-4" aria-hidden />
              {createMutation.isPending ? "Queueing…" : "Run benchmark"}
            </Button>
            <span className="text-xs text-muted-foreground">
              Fix: <code className="rounded bg-muted px-1">datasets/fixtures/bus.jpg</code> (AGPL-3.0 Ultralytics sample, attribution in docs)
            </span>
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-4 xl:grid-cols-3">
        <Card className="xl:col-span-1">
          <CardHeader>
            <CardTitle>Runs</CardTitle>
            <CardDescription>Owner-scoped benchmark history</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            {items.map((run) => (
              <button
                key={run.id}
                type="button"
                onClick={() => setSelectedId(run.id)}
                className={`w-full rounded-md border px-3 py-2 text-left transition-colors ${
                  selected?.id === run.id ? "border-primary/60 bg-primary/10" : "border-border/70 hover:bg-muted/40"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium">{run.model_id}</span>
                  <Badge variant={run.status === "SUCCEEDED" ? "success" : run.status === "FAILED" ? "destructive" : "secondary"}>
                    {run.status}
                  </Badge>
                </div>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  {run.runtime} · {formatDate(run.created_at)}
                </p>
              </button>
            ))}
            {!items.length ? (
              <p className="text-sm text-muted-foreground">
                No benchmark runs yet. Use the form above or run <code className="rounded bg-muted px-1">make benchmark</code>.
              </p>
            ) : null}
          </CardContent>
        </Card>

        <Card className="xl:col-span-2">
          <CardHeader>
            <CardTitle>{selected ? `Measured run ${shortId(selected.id)}` : "Benchmark details"}</CardTitle>
            <CardDescription>
              {selected
                ? `${selected.model_id} · fixture ${selected.fixture_hash.slice(0, 12)}… · ${formatDate(selected.started_at)}`
                : "Select a run to inspect measured latency, parity and environment."}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {selected?.error_message ? <Alert variant="error">{selected.error_message}</Alert> : null}
            {report.runs?.length ? (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Runtime</TableHead>
                    <TableHead>Device</TableHead>
                    <TableHead>Mean</TableHead>
                    <TableHead>p50</TableHead>
                    <TableHead>p95</TableHead>
                    <TableHead>p99</TableHead>
                    <TableHead>FPS</TableHead>
                    <TableHead>Cold start</TableHead>
                    <TableHead>Outputs</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {report.runs.map((run, index) => (
                    <TableRow key={`${run.runtime_requested}-${index}`}>
                      <TableCell className="font-medium">{run.runtime_actual ?? run.runtime_requested}</TableCell>
                      <TableCell>{run.device_actual}</TableCell>
                      <TableCell className="tabular-nums">{run.detector_call?.mean_ms} ms</TableCell>
                      <TableCell className="tabular-nums">{run.detector_call?.p50_ms} ms</TableCell>
                      <TableCell className="tabular-nums">{run.detector_call?.p95_ms} ms</TableCell>
                      <TableCell className="tabular-nums">{run.detector_call?.p99_ms} ms</TableCell>
                      <TableCell className="tabular-nums">{run.detector_call?.throughput_fps}</TableCell>
                      <TableCell className="tabular-nums">{run.cold_start_ms} ms</TableCell>
                      <TableCell className="tabular-nums">
                        {run.outputs_last_frame}
                        {run.labels_last_frame?.length ? (
                          <span className="block text-[11px] text-muted-foreground">{run.labels_last_frame.join(", ")}</span>
                        ) : null}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            ) : null}

            {report.parity ? (
              <div className="rounded-md border border-border/70 p-3">
                <div className="flex items-center justify-between">
                  <p className="text-sm font-medium">Runtime parity on fixture</p>
                  <Badge variant={report.parity.passed ? "success" : "destructive"}>
                    {report.parity.passed ? "within tolerance" : "outside tolerance"}
                  </Badge>
                </div>
                <p className="mt-1 text-xs text-muted-foreground">{report.parity.method}</p>
                <div className="mt-2 space-y-2">
                  {Object.entries(report.parity.comparisons).map(([pair, comp]) => (
                    <div key={pair} className="flex flex-wrap gap-x-5 gap-y-1 text-xs">
                      <span className="font-mono">{pair}</span>
                      <span>class agreement {(comp.class_agreement * 100).toFixed(1)}%</span>
                      <span>mean IoU {comp.mean_iou ?? "—"}</span>
                      <span>max |Δconf| {comp.max_confidence_diff ?? "—"}</span>
                      <span>
                        matched {comp.matched_count} / ref {comp.reference_count} / cand {comp.candidate_count}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            ) : null}

            {report.environment ? (
              <details className="rounded-md border border-border/70 p-3 text-xs">
                <summary className="cursor-pointer font-medium">Environment &amp; report manifest</summary>
                <div className="mt-2 grid gap-x-6 gap-y-1 sm:grid-cols-2">
                  {Object.entries(report.environment).map(([key, value]) => (
                    <div key={key} className="flex justify-between gap-3">
                      <span className="text-muted-foreground">{key}</span>
                      <span className="truncate font-mono">{Array.isArray(value) ? value.join(", ") : String(value)}</span>
                    </div>
                  ))}
                </div>
              </details>
            ) : null}
            {report.limitations?.length ? (
              <ul className="list-disc space-y-1 pl-5 text-xs text-muted-foreground">
                {report.limitations.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            ) : null}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
