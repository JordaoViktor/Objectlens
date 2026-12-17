"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect } from "react";
import {
  Activity,
  Boxes,
  FlaskConical,
  LayoutDashboard,
  LogOut,
  Radio,
  Settings,
  Video,
} from "lucide-react";
import { useAuth } from "@/lib/auth";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const navItems = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/live", label: "Live", icon: Radio },
  { href: "/videos", label: "Videos", icon: Video },
  { href: "/models", label: "Models", icon: Boxes },
  { href: "/benchmarks", label: "Benchmarks", icon: FlaskConical },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const { user, loading, logout } = useAuth();
  const pathname = usePathname();
  const router = useRouter();

  useEffect(() => {
    if (!loading && !user && pathname !== "/login") {
      router.replace("/login");
    }
  }, [loading, user, pathname, router]);

  if (pathname === "/login") {
    return <>{children}</>;
  }

  if (loading || !user) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <div className="flex items-center gap-3 text-sm text-muted-foreground">
          <Activity className="h-4 w-4 animate-pulse" aria-hidden />
          Loading ObjectLens…
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-transparent">
      <div className="mx-auto flex w-full max-w-[1600px] flex-col lg:flex-row">
        <aside className="border-b border-border bg-card/40 lg:sticky lg:top-0 lg:h-screen lg:w-60 lg:shrink-0 lg:border-b-0 lg:border-r">
          <div className="flex items-center gap-3 px-5 py-5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary/15 text-primary">
              <span className="relative flex h-4 w-4 items-center justify-center">
                <span className="absolute h-4 w-4 rounded-full border-2 border-primary" />
                <span className="h-1.5 w-1.5 rounded-full bg-primary" />
              </span>
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight">ObjectLens</p>
              <p className="text-[11px] text-muted-foreground">Detect · Track · Count</p>
            </div>
          </div>
          <nav className="flex gap-1 overflow-x-auto px-3 pb-3 lg:flex-col lg:overflow-visible">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active =
                item.href === "/" ? pathname === "/" : pathname === item.href || pathname.startsWith(`${item.href}/`);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  aria-current={active ? "page" : undefined}
                  className={cn(
                    "flex items-center gap-2.5 rounded-md px-3 py-2 text-sm transition-colors",
                    active
                      ? "bg-primary/15 text-primary"
                      : "text-muted-foreground hover:bg-muted/60 hover:text-foreground",
                  )}
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden />
                  {item.label}
                </Link>
              );
            })}
          </nav>
          <div className="hidden border-t border-border px-4 py-4 lg:block">
            <p className="truncate text-xs text-muted-foreground">{user.email}</p>
            <Button variant="ghost" size="sm" className="mt-2 w-full justify-start" onClick={() => void logout()}>
              <LogOut className="h-4 w-4" aria-hidden />
              Sign out
            </Button>
          </div>
        </aside>
        <div className="min-w-0 flex-1">
          <header className="flex items-center justify-between gap-4 border-b border-border/70 px-4 py-3 sm:px-6">
            <div className="min-w-0">
              <p className="truncate text-sm font-medium">
                {navItems.find((item) =>
                  item.href === "/" ? pathname === "/" : pathname === item.href || pathname.startsWith(`${item.href}/`),
                )?.label || "Session"}
              </p>
              <p className="text-xs text-muted-foreground">
                Local-first computer vision · no cloud inference or footage upload
              </p>
            </div>
            <div className="flex items-center gap-2">
              <span className="hidden rounded-full border border-success/30 bg-success/10 px-2.5 py-0.5 text-[11px] text-success sm:inline">
                Local runtime
              </span>
              <Button variant="ghost" size="sm" className="lg:hidden" onClick={() => void logout()}>
                <LogOut className="h-4 w-4" aria-hidden />
                Sign out
              </Button>
            </div>
          </header>
          <main className="px-4 py-5 sm:px-6 sm:py-6">{children}</main>
        </div>
      </div>
    </div>
  );
}
