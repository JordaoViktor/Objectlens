"use client";

import Link from "next/link";
import { use, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Download, Radio, RefreshCw, Trash2 } from "lucide-react";
import { apiDownload, apiFetch, apiJson } from "@/lib/api";
import {
  analyticsSchema,
  eventListSchema,
  sessionSchema,
  zoneListSchema,
} from "@/lib/schemas";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Alert } from "@/components/ui/alert";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { SessionCharts } from "@/components/analytics/session-charts";
import { formatDate } from "@/lib/utils";

export default function SessionDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const queryClient = useQueryClient();
  const [eventType, setEventType] = useState("");
  const [actionError, setActionError] = useState<string | null>(null);

  const session = useQuery({
    queryKey: ["session", id],
    queryFn: async () => sessionSchema.parse(await apiFetch(`/api/v1/sessions/${id}`)),
    refetchInterval: 4000,
  });
  const events = useQuery({
    queryKey: ["session", id, "events", eventType],
    queryFn: async () =>
      eventListSchema.parse(
        await apiFetch(`/api/v1/sessions/${id}/events?limit=100${eventType ? `&event_type=${encodeURIComponent(eventType)}` : ""}`),
      ),
    refetchInterval: 4000,
  });
  const analytics = useQuery({
    queryKey: ["session", id, "analytics"],
    queryFn: async () => analyticsSchema.parse(await apiFetch(`/api/v1/sessions/${id}/analytics?bucket_seconds=15`)),
    refetchInterval: 5000,
  });
  const zones = useQuery({
    queryKey: ["session", id, "zones"],
    queryFn: async () => zoneListSchema.parse(await apiFetch(`/api/v1/sessions/${id}/zones`)),
  });

  const stopMutation = useMutation({
    mutationFn: async () => apiJson(`/api/v1/sessions/${id}/stop`, "POST"),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["session", id] }),
    onError: (err: Error) => setActionError(err.message),
  });
  const deleteMutation = useMutation({
    mutationFn: async () => apiJson(`/api/v1/sessions/${id}`, "DELETE"),
    onSuccess: () => {
      window.location.href = "/sessions";
    },
    onError: (err: Error) => setActionError(err.message),
  });

  const s = session.data;
  return (
    <div className="space-y-5">
      <PageHeader
        title={s?.name || "Session"}
        description={s ? `${s.source_type} · ${s.model_id} · ${s.runtime ?? "runtime pending"} · epoch ${s.track_epoch}` : "Loading session…"}
        actions={
          <>
            <Button asChild variant="outline" size="sm">
              <Link href="/sessions">
                <ArrowLeft className="h-4 w-4" aria-hidden />
                Sessions
              </Link>
            </Button>
            {s?.status === "ACTIVE" ? (
              <Button asChild size="sm" variant="subtle">
                <Link href="/live">
                  <Radio className="h-4 w-4" aria-hidden />
                  Live view
                </Link>
              </Button>
            ) : null}
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                void session.refetch();
                void events.refetch();
                void analytics.refetch();
              }}
            >
              <RefreshCw className="h-4 w-4" aria-hidden />
              Refresh
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => void apiDownload(`/api/v1/sessions/${id}/export?format=csv`, `objectlens-session-${id.slice(0, 8)}-events.csv`)}
            >
              <Download className="h-4 w-4" aria-hidden />
              CSV
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => void apiDownload(`/api/v1/sessions/${id}/export?format=json`, `objectlens-session-${id.slice(0, 8)}-events.json`)}
            >
              <Download className="h-4 w-4" aria-hidden />
              JSON
            </Button>
            {s?.status === "ACTIVE" || s?.status === "STARTING" ? (
              <Button size="sm" variant="secondary" onClick={() => stopMutation.mutate()} disabled={stopMutation.isPending}>
                Stop session
              </Button>
            ) : null}
            <Button
              size="sm"
              variant="destructive"
              disabled={deleteMutation.isPending}
              onClick={() => {
                if (window.confirm("Delete this session, its events and analytics? This cannot be undone.")) {
                  deleteMutation.mutate();
                }
              }}
            >
              <Trash2 className="h-4 w-4" aria-hidden />
              Delete
            </Button>
          </>
        }
      />

      {actionError ? <Alert variant="error">{actionError}</Alert> : null}
      {session.isError ? <Alert variant="error">Unable to load this session (it may have been deleted).</Alert> : null}

      {s ? (
        <>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Card>
              <CardHeader className="pb-1">
                <CardDescription>Status</CardDescription>
                <CardTitle className="flex items-center gap-2 text-lg">
                  <Badge variant={s.status === "ACTIVE" ? "success" : s.status === "ERROR" ? "destructive" : "secondary"}>
                    {s.status}
                  </Badge>
                </CardTitle>
              </CardHeader>
              <CardContent className="text-xs text-muted-foreground">Started {formatDate(s.started_at)}</CardContent>
            </Card>
            <Card>
              <CardHeader className="pb-1">
                <CardDescription>Frames processed</CardDescription>
                <CardTitle className="text-2xl tabular-nums">{analytics.data?.totals.frames_processed ?? 0}</CardTitle>
              </CardHeader>
              <CardContent className="text-xs text-muted-foreground">
                {analytics.data?.totals.samples ?? 0} metric samples in window
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="pb-1">
                <CardDescription>Average latency</CardDescription>
                <CardTitle className="text-2xl tabular-nums">
                  {analytics.data?.totals.avg_processing_ms != null
                    ? `${analytics.data.totals.avg_processing_ms.toFixed(1)} ms`
                    : "—"}
                </CardTitle>
              </CardHeader>
              <CardContent className="text-xs text-muted-foreground">
                Inference avg {analytics.data?.totals.avg_inference_ms != null ? `${analytics.data.totals.avg_inference_ms.toFixed(1)} ms` : "—"}
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="pb-1">
                <CardDescription>Events</CardDescription>
                <CardTitle className="text-2xl tabular-nums">{events.data?.total ?? 0}</CardTitle>
              </CardHeader>
              <CardContent className="text-xs text-muted-foreground">
                {zones.data?.items.length ?? 0} active zone/tripwire revisions
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Timeline &amp; latency</CardTitle>
              <CardDescription>Time-bucketed counts and measured inference/processing latency (source events only, no frames stored).</CardDescription>
            </CardHeader>
            <CardContent>
              {analytics.data ? <SessionCharts analytics={analytics.data} /> : <p className="text-sm text-muted-foreground">Loading analytics…</p>}
            </CardContent>
          </Card>

          <div className="grid gap-4 xl:grid-cols-3">
            <Card className="xl:col-span-2">
              <CardHeader className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <CardTitle>Event history</CardTitle>
                  <CardDescription>Metadata-only rows — no raw images are stored for live sessions.</CardDescription>
                </div>
                <select
                  aria-label="Filter event type"
                  className="h-8 rounded-md border border-input bg-background/60 px-2 text-xs"
                  value={eventType}
                  onChange={(event) => setEventType(event.target.value)}
                >
                  <option value="">All event types</option>
                  <option value="zone_enter">Zone enter</option>
                  <option value="zone_exit">Zone exit</option>
                  <option value="dwell">Dwell</option>
                  <option value="line_cross">Line cross</option>
                </select>
              </CardHeader>
              <CardContent>
                {events.data?.items.length ? (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Type</TableHead>
                        <TableHead>Label</TableHead>
                        <TableHead>Track</TableHead>
                        <TableHead>Zone</TableHead>
                        <TableHead>Source ms</TableHead>
                        <TableHead>Dwell / dir</TableHead>
                        <TableHead>Conf</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {events.data.items.map((event) => (
                        <TableRow key={event.id}>
                          <TableCell>
                            <Badge variant={event.event_type === "line_cross" ? "warning" : event.event_type === "dwell" ? "accent" : "default"}>
                              {event.event_type}
                            </Badge>
                          </TableCell>
                          <TableCell>{event.label}</TableCell>
                          <TableCell className="font-mono text-xs">#{event.track_id}</TableCell>
                          <TableCell className="font-mono text-[11px]">{event.zone_key?.slice(0, 8) ?? "—"}</TableCell>
                          <TableCell className="tabular-nums">{event.timestamp_ms}</TableCell>
                          <TableCell className="text-xs">
                            {event.dwell_ms != null ? `${(event.dwell_ms / 1000).toFixed(2)} s` : event.direction ?? event.reason ?? "—"}
                          </TableCell>
                          <TableCell className="tabular-nums">{(event.confidence * 100).toFixed(0)}%</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                ) : (
                  <p className="py-6 text-center text-sm text-muted-foreground">No events match this filter yet.</p>
                )}
              </CardContent>
            </Card>

            <div className="space-y-4">
              <Card>
                <CardHeader>
                  <CardTitle>Events by type</CardTitle>
                </CardHeader>
                <CardContent className="space-y-2 text-sm">
                  {Object.entries(analytics.data?.events_by_type ?? {}).map(([type, count]) => (
                    <div key={type} className="flex justify-between">
                      <span className="text-muted-foreground">{type}</span>
                      <span className="tabular-nums">{count}</span>
                    </div>
                  ))}
                  {!Object.keys(analytics.data?.events_by_type ?? {}).length ? (
                    <p className="text-muted-foreground">No events in this window.</p>
                  ) : null}
                </CardContent>
              </Card>
              <Card>
                <CardHeader>
                  <CardTitle>Zones &amp; tripwires</CardTitle>
                  <CardDescription>Immutable revisions, normalized coordinates.</CardDescription>
                </CardHeader>
                <CardContent className="space-y-2 text-sm">
                  {zones.data?.items.map((zone) => (
                    <div key={`${zone.zone_key}-${zone.revision}`} className="rounded-md border border-border/70 px-3 py-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium">{zone.name}</span>
                        <Badge variant={zone.kind === "tripwire" ? "warning" : "default"}>
                          {zone.kind} r{zone.revision}
                        </Badge>
                      </div>
                      <p className="text-xs text-muted-foreground">
                        {zone.points.length} points · direction {zone.direction}
                      </p>
                    </div>
                  ))}
                  {!zones.data?.items.length ? <p className="text-muted-foreground">No active zones.</p> : null}
                </CardContent>
              </Card>
              <Card>
                <CardHeader>
                  <CardTitle>Session details</CardTitle>
                </CardHeader>
                <CardContent className="space-y-1 text-xs text-muted-foreground">
                  <p>Session: <span className="font-mono">{s.id}</span></p>
                  <p>Config revision: {s.config_revision}</p>
                  <p>Track epoch: {s.track_epoch}</p>
                  <p>Created: {formatDate(s.created_at)}</p>
                  <p>Ended: {formatDate(s.ended_at)}</p>
                  {s.last_error ? <p className="text-destructive">Last error: {s.last_error}</p> : null}
                </CardContent>
              </Card>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
