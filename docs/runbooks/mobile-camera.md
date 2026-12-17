# Runbook — phone camera over LAN (HTTPS) and WebRTC

## Secure context rule

Browsers require a secure context for `navigator.mediaDevices.getUserMedia`. `localhost` is secure
on the computer, but `http://192.168.x.x:3000` from a phone is **not**; do not disable browser
security. A phone's own `localhost` points to the phone, not your Mac. Options:

1. **Preferred local demo:** use `make demo` on the computer and the **Simulated demo** source on a
   phone/desktop browser; no camera permission is needed. This is labelled simulated.
2. **Real phone camera over HTTPS LAN:** put a locally-trusted reverse proxy (Caddy or equivalent)
   in front of the web and API services, bound to your Mac's LAN IP, with certificates from a
   local CA that the phone trusts. Example Caddyfile (adapt paths/ports):

```caddyfile
https://objectlens.local:8443 {
  tls internal
  handle /api/* { reverse_proxy 127.0.0.1:8000 }
  handle /health/* { reverse_proxy 127.0.0.1:8000 }
  handle { reverse_proxy 127.0.0.1:3000 }
}
```

Set `.env`:
```dotenv
ALLOWED_ORIGINS=https://objectlens.local:8443
COOKIE_SECURE=true
NEXT_PUBLIC_WS_BASE=wss://objectlens.local:8443
```
When using same-origin HTTPS proxy, WebSocket path `/api/v1/sessions/{id}/stream` should proxy with
upgrade headers (Caddy handles upgrades automatically). Rebuild the web app after changing
`NEXT_PUBLIC_WS_BASE` (it is baked into the client bundle).

Install/trust the local CA certificate on the phone (iOS: install profile then Settings > General
> About > Certificate Trust Settings; Android: install CA cert in user trust store), join the same
LAN/Wi‑Fi, and allow the port through the macOS firewall. Never expose the service publicly by
default; bind proxy to LAN interface only. Prefer `objectlens.local` mDNS name or configure local
DNS so the certificate name matches the URL.

## Camera facing and Safari/Chrome behavior

- Camera starts only after pressing Start; `getUserMedia({video, audio:false})` then
  `muted playsInline` video. Front/rear selector uses `facingMode: user/environment` plus
  `enumerateDevices()` after permission. Switching camera stops the old tracks and restarts the
  session (new tracking epoch). On iOS use HTTPS + Safari; Chrome/Firefox may differ.
- If permission is denied: UI explains how to re-enable (site settings / browser lock icon), never
  shows active dot, and resumes only after retry. If camera is busy, close other apps.
- Pause stops submitting frames (server idle timeout is extended by pings while connected). Stop
  stops tracks, closes WebSocket/peer connection, stops session server-side and releases resources.
  Navigate away triggers cleanup (keepalive stop + track stop). Verify no camera indicator remains.

## WebRTC on LAN

- Browser creates a non-trickle offer with host candidates (no public STUN/TURN by default) and
  posts SDP to `/api/v1/sessions/{id}/rtc/offer` with CSRF/cookie auth; server answers complete ICE.
- Phone and Mac must be on same LAN; UDP must be allowed through the macOS firewall. Both devices'
  host candidates must be reachable. If ICE fails, UI automatically falls back to bounded JPEG WS
  with a clear notice and a fresh session/epoch.
- Remote NAT traversal would require separately configured STUN/TURN (not provisioned; no paid
  relay). Use only on trusted LAN.
- Metadata arrives on the authenticated WebSocket; browser overlays expire after 1.5 s and do not
  claim cross-clock latency. Verify stream stops after Stop/navigation.
- Manual verification checklist (not completed on hardware in the recorded run):
  1. Start HTTPS proxy, open `https://<host>:8443` on phone, sign in.
  2. Grant camera permission; select rear camera; start; confirm preview + boxes.
  3. Switch front camera; confirm session restart/epoch changes and old tracks released.
  4. Select WebRTC; allow offer/answer; confirm `ACTIVE · WebRTC media`; disconnect Wi‑Fi briefly
     to observe fallback or disconnect state; Stop; confirm camera indicator turns off.
  5. Reload/navigate away and confirm server session becomes STOPPED/EXPIRED and WS stops.
