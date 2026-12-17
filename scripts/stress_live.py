#!/usr/bin/env python3
"""Live pipeline stress test: bounded latest-frame WS stream + memory sampling.

Usage:
  API_URL=http://127.0.0.1:8000 STRESS_EMAIL=... STRESS_PASSWORD=... \
    python scripts/stress_live.py --duration 600 --fps 8 --pid <api_pid> --out docs/benchmarks/live-stress.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

import cv2  # noqa: E402
import httpx  # noqa: E402
import numpy as np  # noqa: E402
import websockets  # noqa: E402

from objectlens.media.frames import pack_frame_packet  # noqa: E402


def make_jpeg(index: int) -> bytes:
    frame = np.full((360, 640, 3), 32, dtype=np.uint8)
    t = ((index * 4) % 240) / 239
    px = int((0.05 + 0.8 * t) * 640)
    cv2.rectangle(frame, (px, 108), (px + 56, 218), (0, 0, 255), -1)
    cx = int((0.85 - 0.65 * t) * 640)
    cv2.rectangle(frame, (cx, 244), (cx + 110, 298), (0, 220, 0), -1)
    cv2.rectangle(frame, (51, 259), (93, 299), (255, 0, 0), -1)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    return encoded.tobytes()


def rss_kb(pid: int) -> int | None:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) if out else None
    except Exception:  # noqa: BLE001
        return None


async def run(args: argparse.Namespace) -> dict:
    base_url = args.api_url.rstrip("/")
    email = os.environ.get("STRESS_EMAIL") or os.environ.get("E2E_EMAIL")
    password = os.environ.get("STRESS_PASSWORD") or os.environ.get("E2E_PASSWORD")
    if not email or not password:
        raise SystemExit("Set STRESS_EMAIL/STRESS_PASSWORD or E2E_EMAIL/E2E_PASSWORD")
    memory_samples: list[dict] = []
    stop_sampler = asyncio.Event()

    async def sample_memory() -> None:
        while not stop_sampler.is_set():
            memory_samples.append({"t": round(time.monotonic() - started, 1), "rss_kb": rss_kb(args.pid) if args.pid else None})
            try:
                await asyncio.wait_for(stop_sampler.wait(), timeout=10)
            except TimeoutError:
                pass

    async with httpx.AsyncClient(base_url=base_url) as client:
        r = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
        r.raise_for_status()
        csrf = client.cookies.get("ol_csrf")
        headers = {"X-CSRF-Token": csrf}
        r = await client.post(
            "/api/v1/sessions",
            headers=headers,
            json={"name": f"Stress {args.duration}s", "source_type": "demo", "transport": "ws", "mode": "detect", "model_id": "demo-synthetic", "runtime": "fake"},
        )
        r.raise_for_status()
        session_id = r.json()["id"]
        r = await client.post(f"/api/v1/sessions/{session_id}/start", headers=headers)
        r.raise_for_status()
        cookie_header = "; ".join(f"{k}={v}" for k, v in client.cookies.items())
        ws_url = args.ws_url or base_url.replace("http://", "ws://").replace("https://", "wss://") + f"/api/v1/sessions/{session_id}/stream"
        started = time.monotonic()
        sampler = asyncio.create_task(sample_memory())
        detections_msgs = 0
        zone_events = 0
        dropped_frames = 0
        processed_fps_last = 0.0
        inference_ms: list[float] = []
        processing_ms: list[float] = []
        errors = 0
        sent = 0
        outstanding_seq: int | None = None
        last_seq = 0
        outstanding_since = 0.0
        deadline = started + args.duration
        try:
            async with websockets.connect(ws_url, additional_headers={"Cookie": cookie_header, "Origin": "http://localhost:13010"}) as ws:
                async def receiver() -> None:
                    nonlocal detections_msgs, zone_events, dropped_frames, processed_fps_last, errors, outstanding_seq
                    async for raw in ws:
                        if isinstance(raw, bytes):
                            continue
                        msg = json.loads(raw)
                        mtype = msg.get("type")
                        if mtype == "detections":
                            detections_msgs += 1
                            dropped_frames = msg["metrics"]["dropped_frames"]
                            processed_fps_last = msg["metrics"]["processed_fps"]
                            inference_ms.append(msg["inference_ms"])
                            processing_ms.append(msg["processing_ms"])
                            if outstanding_seq is not None and msg["frame_id"] >= outstanding_seq:
                                outstanding_seq = None
                        elif mtype == "zone_event":
                            zone_events += 1
                        elif mtype == "error":
                            errors += 1
                            if msg.get("code") == "frame_dropped":
                                outstanding_seq = None
                        if time.monotonic() >= deadline:
                            return

                recv_task = asyncio.create_task(receiver())
                interval = 1.0 / args.fps
                next_tick = time.monotonic()
                while time.monotonic() < deadline:
                    now = time.monotonic()
                    if outstanding_seq is not None and now - outstanding_since > args.credit_timeout:
                        outstanding_seq = None
                    if outstanding_seq is None:
                        last_seq += 1
                        sent += 1
                        packet = pack_frame_packet(last_seq, int((now - started) * 1000), make_jpeg(last_seq))
                        await ws.send(packet)
                        outstanding_seq = last_seq
                        outstanding_since = time.monotonic()
                    next_tick += interval
                    delay = max(0.0, min(interval, next_tick - time.monotonic()))
                    if delay > 0:
                        await asyncio.sleep(delay)
                    elif next_tick < time.monotonic() - interval * 2:
                        next_tick = time.monotonic()
                recv_task.cancel()
                try:
                    await recv_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
        finally:
            stop_sampler.set()
            await sampler
            r = await client.post(f"/api/v1/sessions/{session_id}/stop", headers=headers)
            stop_status = r.status_code
        elapsed = time.monotonic() - started
        rss_values = [m["rss_kb"] for m in memory_samples if m["rss_kb"] is not None]
        report = {
            "schema_version": 1,
            "generated_at": datetime.now(UTC).isoformat(),
            "duration_seconds": round(elapsed, 2),
            "target_fps": args.fps,
            "session_id": session_id,
            "transport": "ws-jpeg",
            "model": "demo-synthetic (fake detector; stress test of bounded pipeline, not model quality)",
            "frames_sent": sent,
            "detections_messages": detections_msgs,
            "delivery_ratio": round(detections_msgs / sent, 4) if sent else None,
            "zone_events": zone_events,
            "dropped_frames_total": dropped_frames,
            "errors": errors,
            "processed_fps_last": processed_fps_last,
            "inference_ms_mean": round(sum(inference_ms) / len(inference_ms), 3) if inference_ms else None,
            "processing_ms_mean": round(sum(processing_ms) / len(processing_ms), 3) if processing_ms else None,
            "api_rss_kb_first": rss_values[0] if rss_values else None,
            "api_rss_kb_last": rss_values[-1] if rss_values else None,
            "api_rss_kb_max": max(rss_values) if rss_values else None,
            "api_rss_kb_min": min(rss_values) if rss_values else None,
            "api_rss_growth_kb": (rss_values[-1] - rss_values[0]) if len(rss_values) >= 2 else None,
            "memory_samples": memory_samples,
            "stop_status": stop_status,
            "notes": [
                "Bounded mailbox is expected to drop frames if client outpaces processing; one credit limits drops.",
                "Memory growth tolerance: transient allocator/pool growth; monitor max RSS and trend over the run.",
                "Fake detector is used so the test is deterministic and does not require weights; it exercises decode, WS, mailbox, tracking, zone events and persistence paths.",
            ],
        }
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "memory_samples"}, indent=2))
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=os.environ.get("API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--ws-url", default="")
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--credit-timeout", type=float, default=2.0)
    parser.add_argument("--pid", type=int, default=0)
    parser.add_argument("--out", default="docs/benchmarks/live-stress.json")
    args = parser.parse_args()
    asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
