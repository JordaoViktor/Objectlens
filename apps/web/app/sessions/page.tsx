"use client";

import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { apiFetch } from "@/lib/api";
import { sessionListSchema } from "@/lib/schemas";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { formatDate, shortId } from "@/lib/utils";

export default function SessionsPage() {
  const sessions = useQuery({
    queryKey: ["sessions", "all"],
    queryFn: async () => sessionListSchema.parse(await apiFetch("/api/v1/sessions?limit=100")),
    refetchInterval: 5000,
  });
  return (
    <div>
      <PageHeader title="Sessions" description="Live, demo and offline analysis sessions with events, analytics and exports." />
      <Card>
        <CardContent className="p-0">
          <div className="divide-y divide-border/70">
            {sessions.data?.items.map((session) => (
              <div key={session.id} className="flex flex-wrap items-center justify-between gap-3 px-5 py-3">
                <div className="min-w-0">
                  <Link href={`/sessions/${session.id}`} className="text-sm font-medium hover:text-primary">
                    {session.name}
                  </Link>
                  <p className="text-xs text-muted-foreground">
                    {shortId(session.id)} · {session.source_type} · {session.model_id} · epoch {session.track_epoch} ·{" "}
                    {formatDate(session.created_at)}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant="outline">{session.mode}</Badge>
                  <Badge variant={session.status === "ACTIVE" ? "success" : session.status === "ERROR" ? "destructive" : "secondary"}>
                    {session.status}
                  </Badge>
                </div>
              </div>
            ))}
            {!sessions.data?.items.length ? (
              <p className="px-5 py-8 text-sm text-muted-foreground">No sessions yet.</p>
            ) : null}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
