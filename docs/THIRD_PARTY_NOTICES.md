# Third-party notices and license inventory

ObjectLens application code and original assets are licensed **AGPL-3.0-or-later**.

| Component | License | Notes / attribution |
|---|---|---|
| Ultralytics YOLO (code, `yolo11n.pt`, ONNX export) | AGPL-3.0 | https://github.com/ultralytics/ultralytics · https://www.ultralytics.com/license |
| Ultralytics sample `bus.jpg` + derivative `demo-bus.mp4` | AGPL-3.0 | Public sample asset from https://ultralytics.com/images/bus.jpg used under AGPL-3.0 |
| MediaPipe / MediaPipe Tasks assets | Apache-2.0 | Pose Landmarker Lite and Hand Landmarker float16 from Google model cards |
| PyTorch, torchvision | BSD-3-Clause | https://pytorch.org |
| ONNX Runtime | MIT | https://onnxruntime.ai |
| OpenCV | Apache-2.0 | `opencv-python` base; optional landmarks extra installs `opencv-contrib-python` (same version; see runbook) |
| NumPy | BSD-3-Clause | |
| FastAPI, Starlette, Pydantic | MIT / BSD-3-Clause | |
| SQLAlchemy, Alembic, psycopg | MIT / LGPL-3.0 (psycopg) / BSD-3-Clause | |
| Celery, Redis-py | BSD-3-Clause / MIT | |
| Prometheus client, OpenTelemetry SDK | Apache-2.0 | |
| aiortc, PyAV | BSD-3-Clause / BSD-3-Clause | PyAV bundles FFmpeg LGPL/GPL components depending on build |
| Next.js, React | MIT | |
| Tailwind CSS, Radix Slot, class-variance-authority, clsx, tailwind-merge | MIT / Apache-2.0 | |
| TanStack Query, Zod, Recharts, Lucide | MIT / ISC | Icons via Lucide (ISC) |
| Vitest, Testing Library, Playwright, ESLint, TypeScript | MIT / Apache-2.0 | |

Original synthetic fixtures (`datasets/example`, `datasets/fixtures/synthetic-demo.mp4`) are
released CC0-1.0. No personal footage, private datasets, credentials or large weights are committed.
No third-party fonts are bundled. Verify dependency versions in `apps/api/uv.lock` and
`pnpm-lock.yaml`; `docs/verification.md` records audit results.
