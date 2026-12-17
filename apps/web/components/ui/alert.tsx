import * as React from "react";
import { cn } from "@/lib/utils";

type AlertVariant = "info" | "warning" | "error" | "success";

const styles: Record<AlertVariant, string> = {
  info: "border-accent/30 bg-accent/10 text-foreground",
  warning: "border-warning/40 bg-warning/10 text-foreground",
  error: "border-destructive/40 bg-destructive/10 text-foreground",
  success: "border-success/40 bg-success/10 text-foreground",
};

export function Alert({
  variant = "info",
  className,
  children,
  ...props
}: React.HTMLAttributes<HTMLDivElement> & { variant?: AlertVariant }) {
  return (
    <div role="status" className={cn("rounded-md border px-4 py-3 text-sm", styles[variant], className)} {...props}>
      {children}
    </div>
  );
}
