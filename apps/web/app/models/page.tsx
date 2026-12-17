"use client";

import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, ShieldAlert, XCircle } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { capabilitiesSchema } from "@/lib/schemas";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Alert } from "@/components/ui/alert";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";

export default function ModelsPage() {
  const capabilities = useQuery({
    queryKey: ["capabilities"],
    queryFn: async () => capabilitiesSchema.parse(await apiFetch("/api/v1/capabilities")),
  });
  const caps = capabilities.data;
  return (
    <div className="space-y-5">
      <PageHeader
        title="Models & capabilities"
        description="Only checksum-verified artifacts from the approved manifest can be loaded. Arbitrary model upload is intentionally not supported."
      />
      {caps?.manifest_error ? <Alert variant="error">{caps.manifest_error}</Alert> : null}

      <Card>
        <CardHeader>
          <CardTitle>Runtime environment</CardTitle>
          <CardDescription>Actual providers detected on this host. Availability is reported honestly rather than promised.</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-3 text-sm sm:grid-cols-2 xl:grid-cols-4">
          <div className="rounded-md border border-border/70 p-3">
            <p className="text-xs text-muted-foreground">PyTorch</p>
            <p className="mt-1 font-medium">{caps?.runtime.pytorch.available ? caps.runtime.pytorch.version : "Unavailable"}</p>
            <p className="text-xs text-muted-foreground">MPS verified: {caps?.runtime.pytorch.mps ? "available" : "not available"}</p>
          </div>
          <div className="rounded-md border border-border/70 p-3">
            <p className="text-xs text-muted-foreground">ONNX Runtime providers</p>
            <p className="mt-1 font-medium">{caps?.runtime.onnxruntime_providers.length ?? 0} detected</p>
            <p className="truncate text-xs text-muted-foreground">{caps?.runtime.onnxruntime_providers.join(", ") || "—"}</p>
          </div>
          <div className="rounded-md border border-border/70 p-3">
            <p className="text-xs text-muted-foreground">Configured runtime</p>
            <p className="mt-1 font-medium">{caps?.runtime.inference_runtime ?? "—"}</p>
            <p className="text-xs text-muted-foreground">Device preference: {caps?.runtime.inference_device ?? "—"}</p>
          </div>
          <div className="rounded-md border border-border/70 p-3">
            <p className="text-xs text-muted-foreground">Landmarks (optional)</p>
            <p className="mt-1 font-medium">{caps?.landmarks.mediapipe_installed ? "MediaPipe installed" : "MediaPipe unavailable"}</p>
            <p className="text-xs text-muted-foreground">Modes: {caps?.landmarks.modes.join(", ") || "detect only"}</p>
          </div>
        </CardContent>
      </Card>

      {caps?.models.map((model) => (
        <Card key={model.id}>
          <CardHeader className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle className="flex flex-wrap items-center gap-2">
                {model.display_name}
                <Badge variant={model.status === "approved" ? "success" : "warning"}>{model.status}</Badge>
                {model.family === "fake" ? <Badge variant="destructive">demo/test only</Badge> : null}
              </CardTitle>
              <CardDescription>
                id <code className="rounded bg-muted px-1 text-xs">{model.id}</code> · {model.family} · task {model.task} · input{" "}
                {model.input_size}px · {model.labels.length} classes
              </CardDescription>
            </div>
            <div className="text-right text-xs text-muted-foreground">Benchmark: {model.benchmark_status}</div>
          </CardHeader>
          <CardContent className="space-y-4">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Runtime</TableHead>
                  <TableHead>Artifact</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Device support</TableHead>
                  <TableHead>Source / generator</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {Object.entries(model.runtimes).map(([runtime, info]) => (
                  <TableRow key={runtime}>
                    <TableCell className="font-medium">{runtime}</TableCell>
                    <TableCell className="font-mono text-xs">{info.filename || "—"}</TableCell>
                    <TableCell>
                      {info.filename === "" ? (
                        <Badge variant="secondary">built-in stub</Badge>
                      ) : info.verified ? (
                        <Badge variant="success" className="gap-1">
                          <CheckCircle2 className="h-3 w-3" aria-hidden /> verified
                        </Badge>
                      ) : info.exists ? (
                        <Badge variant="warning">checksum not verified</Badge>
                      ) : (
                        <Badge variant="destructive" className="gap-1">
                          <XCircle className="h-3 w-3" aria-hidden /> missing
                        </Badge>
                      )}
                    </TableCell>
                    <TableCell className="text-xs">{info.device_support.join(", ")}</TableCell>
                    <TableCell className="max-w-xs truncate text-xs text-muted-foreground">
                      {info.generated_by ?? info.url ?? "—"}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <div className="flex flex-wrap items-start gap-2 rounded-md border border-border/70 p-3 text-xs text-muted-foreground">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-warning" aria-hidden />
              <p>
                Code license: <strong>{model.license.code}</strong> · weights: <strong>{model.license.weights}</strong> · source{" "}
                {model.license.source}
                {model.license.notes ? ` — ${model.license.notes}` : ""}
              </p>
            </div>
          </CardContent>
        </Card>
      ))}

      {caps?.models.length === 0 ? (
        <Alert variant="warning">
          No models are currently available. Run <code className="rounded bg-muted px-1">make models</code> to download checksum-verified approved weights.
        </Alert>
      ) : null}
    </div>
  );
}
