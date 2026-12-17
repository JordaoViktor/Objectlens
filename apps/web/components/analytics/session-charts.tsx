"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Analytics } from "@/lib/schemas";

const tooltipStyle = {
  backgroundColor: "hsl(222 40% 9%)",
  border: "1px solid hsl(217 28% 22%)",
  borderRadius: 8,
  fontSize: 12,
};

export function SessionCharts({ analytics }: { analytics: Analytics }) {
  const data = analytics.timeline.map((bucket) => ({
    time: new Date(bucket.bucket_start).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    frames: bucket.frames_processed,
    dropped: bucket.frames_dropped,
    detections: bucket.detections,
    events: bucket.events,
    inference: bucket.avg_inference_ms ?? 0,
    processing: bucket.avg_processing_ms ?? 0,
  }));
  if (data.length === 0) {
    return (
      <p className="rounded-md border border-dashed border-border px-4 py-8 text-center text-sm text-muted-foreground">
        No analytics buckets in the selected window yet. Live sessions flush metrics every second; offline jobs
        populate buckets as frames are processed.
      </p>
    );
  }
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <div className="h-64 w-full">
        <p className="mb-2 text-xs font-medium text-muted-foreground">Frames, detections and events per bucket</p>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 5, right: 10, left: -18, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="hsl(217 28% 19%)" />
            <XAxis dataKey="time" tick={{ fontSize: 10, fill: "hsl(215 20% 65%)" }} />
            <YAxis tick={{ fontSize: 10, fill: "hsl(215 20% 65%)" }} allowDecimals={false} />
            <Tooltip contentStyle={tooltipStyle} />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            <Line type="monotone" dataKey="frames" name="Frames" stroke="#2dd4bf" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="detections" name="Detections" stroke="#38bdf8" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="events" name="Events" stroke="#f59e0b" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="dropped" name="Dropped" stroke="#fb7185" strokeWidth={1.5} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div className="h-64 w-full">
        <p className="mb-2 text-xs font-medium text-muted-foreground">Average latency per bucket (ms)</p>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 5, right: 10, left: -18, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="hsl(217 28% 19%)" />
            <XAxis dataKey="time" tick={{ fontSize: 10, fill: "hsl(215 20% 65%)" }} />
            <YAxis tick={{ fontSize: 10, fill: "hsl(215 20% 65%)" }} />
            <Tooltip contentStyle={tooltipStyle} />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            <Bar dataKey="inference" name="Inference" fill="#2dd4bf" radius={[3, 3, 0, 0]} />
            <Bar dataKey="processing" name="Processing" fill="#38bdf8" radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
