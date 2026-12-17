"""Ultralytics PyTorch detector with verified MPS/CPU device selection."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from objectlens.core.errors import CapabilityUnavailableError
from objectlens.domain.models import BBox, RawDetection
from objectlens.vision.interfaces import DetectorCapabilities, DetectorConfig

logger = logging.getLogger(__name__)


class TorchYoloDetector:
    def __init__(
        self,
        *,
        model_id: str,
        checkpoint_path: Path,
        labels: tuple[str, ...],
        device_preference: str = "auto",
        family: str = "ultralytics-yolo",
    ) -> None:
        self.model_id = model_id
        self._checkpoint_path = checkpoint_path
        self._labels = labels
        self._family = family
        self._device_preference = device_preference
        self._device = "cpu"
        self._model: object | None = None
        self._loaded = False
        self._fallback_reason: str | None = None

    @property
    def runtime(self) -> str:
        return "pytorch-mps" if self._device == "mps" else "pytorch-cpu"

    @property
    def device(self) -> str:
        return self._device

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    def _load_model(self, device: str) -> object:
        from ultralytics import YOLO  # type: ignore[attr-defined]

        os.environ.setdefault("YOLO_OFFLINE", "true")
        model = YOLO(str(self._checkpoint_path), task="detect")
        self._validate_names(model)
        return model

    def _validate_names(self, model: object) -> None:
        names = getattr(model, "names", None)
        if not isinstance(names, dict):
            return
        ordered = [str(names[i]) for i in sorted(names)]
        if ordered != list(self._labels):
            raise CapabilityUnavailableError(
                f"Model label map mismatch for {self.model_id}: weights do not match manifest labels"
            )

    def _smoke_test(self, model: object, device: str) -> None:
        import torch

        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        with torch.inference_mode():
            model.predict(  # type: ignore[attr-defined]
                source=dummy,
                imgsz=320,
                conf=0.25,
                verbose=False,
                device=device,
            )
        if device == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()

    def _select_device(self) -> str:
        if self._device_preference in {"cpu", "cuda"}:
            return self._device_preference
        try:
            import torch

            mps_available = bool(torch.backends.mps.is_available())
        except Exception:
            mps_available = False
        if self._device_preference == "mps":
            if not mps_available:
                raise CapabilityUnavailableError("PyTorch MPS requested but not available")
            return "mps"
        return "mps" if mps_available else "cpu"

    def load(self) -> None:
        if self._loaded:
            return
        if not self._checkpoint_path.is_file():
            raise CapabilityUnavailableError(f"Checkpoint missing: {self._checkpoint_path}")
        requested = self._device_preference
        selected = self._select_device()
        try:
            model = self._load_model(selected)
            self._smoke_test(model, selected)
            self._device = selected
            self._model = model
        except Exception as exc:
            if requested in {"auto"} and selected != "cpu":
                self._fallback_reason = f"{selected} smoke test failed: {exc}"
                logger.warning(
                    "accelerator_fallback",
                    extra={"extra_fields": {"requested": selected, "reason": str(exc)}},
                )
                model = self._load_model("cpu")
                self._smoke_test(model, "cpu")
                self._device = "cpu"
                self._model = model
            else:
                raise CapabilityUnavailableError(f"Unable to load detector: {exc}") from exc
        self._loaded = True

    def warmup(self, input_size: int) -> None:
        if not self._loaded:
            self.load()
        import torch

        dummy = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        with torch.inference_mode():
            assert self._model is not None
            self._model.predict(  # type: ignore[attr-defined]
                source=dummy, imgsz=input_size, conf=0.25, verbose=False, device=self._device
            )
        if self._device == "mps":
            torch.mps.synchronize()

    def detect(self, frame_bgr: np.ndarray, config: DetectorConfig) -> list[RawDetection]:
        if not self._loaded:
            self.load()
        import torch

        assert self._model is not None
        height, width = frame_bgr.shape[:2]
        kwargs: dict[str, object] = {
            "source": frame_bgr,
            "imgsz": config.input_size,
            "conf": config.confidence,
            "iou": config.iou,
            "max_det": config.max_detections,
            "device": self._device,
            "verbose": False,
            "half": False,
        }
        if config.classes is not None:
            kwargs["classes"] = list(config.classes)
        with torch.inference_mode():
            results = self._model.predict(**kwargs)  # type: ignore[attr-defined]
        if self._device == "mps":
            torch.mps.synchronize()
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        confs = boxes.conf.detach().cpu().numpy().astype(np.float32)
        cls_ids = boxes.cls.detach().cpu().numpy().astype(np.int32)
        output: list[RawDetection] = []
        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, cls_ids, strict=False):
            if not np.isfinite([x1, y1, x2, y2, conf]).all():
                continue
            if not 0 <= int(cls_id) < len(self._labels):
                continue
            try:
                bbox = BBox.from_xyxy(
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2),
                    width=float(width),
                    height=float(height),
                    clamp=True,
                )
            except ValueError:
                continue
            output.append(
                RawDetection(
                    class_id=int(cls_id),
                    label=self._labels[int(cls_id)],
                    confidence=float(min(max(conf, 0.0), 1.0)),
                    bbox=bbox,
                )
            )
        return output[: config.max_detections]

    def capabilities(self) -> DetectorCapabilities:
        reason = self._fallback_reason
        if not self._loaded:
            reason = "not loaded yet"
        return DetectorCapabilities(
            model_id=self.model_id,
            family=self._family,
            runtime=self.runtime,
            device=self._device,
            labels=self._labels,
            ready=self._checkpoint_path.is_file(),
            reason=reason,
        )

    def close(self) -> None:
        self._model = None
        self._loaded = False
