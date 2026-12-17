export class ApiError extends Error {
  status: number;
  code: string;
  details: unknown;

  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "";

function getCookie(name: string): string | null {
  if (typeof document === "undefined") return null;
  const parts = document.cookie.split(";").map((part) => part.trim());
  for (const part of parts) {
    if (part.startsWith(`${name}=`)) {
      return decodeURIComponent(part.slice(name.length + 1));
    }
  }
  return null;
}

export function getCsrfToken(): string | null {
  return getCookie("ol_csrf");
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const method = (init.method || "GET").toUpperCase();
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (method !== "GET" && method !== "HEAD") {
    const csrf = getCsrfToken();
    if (csrf) headers.set("X-CSRF-Token", csrf);
  }
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      method,
      headers,
      credentials: "include",
    });
  } catch {
    throw new ApiError(0, "network_error", "Network request failed. Is the API running?");
  }
  const contentType = response.headers.get("content-type") || "";
  if (!response.ok) {
    let code = `http_${response.status}`;
    let message = `Request failed (${response.status})`;
    let details: unknown;
    if (contentType.includes("application/json")) {
      try {
        const body = (await response.json()) as {
          error?: { code?: string; message?: string; details?: unknown };
          detail?: string;
        };
        if (body.error) {
          code = body.error.code || code;
          message = body.error.message || message;
          details = body.error.details;
        } else if (body.detail) {
          message = body.detail;
        }
      } catch {
        // keep default error
      }
    }
    throw new ApiError(response.status, code, message, details);
  }
  if (response.status === 204) return undefined as T;
  if (contentType.includes("application/json")) {
    return (await response.json()) as T;
  }
  return (await response.text()) as unknown as T;
}

export async function apiJson<T>(path: string, method: string, body?: unknown): Promise<T> {
  return apiFetch<T>(path, {
    method,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

export async function apiDownload(path: string, filename: string): Promise<void> {
  const response = await fetch(`${API_BASE}${path}`, { credentials: "include" });
  if (!response.ok) {
    throw new ApiError(response.status, "download_failed", "Download failed");
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function wsBaseUrl(): string {
  // On HTTPS (e.g., phone over the local Caddy TLS proxy), use same-origin WSS so
  // WebSocket upgrades are proxied alongside REST and cookies stay host-bound.
  if (typeof window !== "undefined" && window.location.protocol === "https:") {
    return `wss://${window.location.host}`;
  }
  const configured = process.env.NEXT_PUBLIC_WS_BASE;
  if (typeof window === "undefined") return configured || "ws://localhost:8000";
  if (configured) {
    try {
      const url = new URL(configured);
      // Keep cookies host-bound: use the same hostname the page was opened with.
      if (url.hostname === "localhost" || url.hostname === "127.0.0.1") {
        url.hostname = window.location.hostname;
      }
      return url.toString().replace(/\/$/, "");
    } catch {
      return configured.replace(/\/$/, "");
    }
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const port = process.env.NEXT_PUBLIC_API_PORT || "8000";
  return `${protocol}//${window.location.hostname}:${port}`;
}
