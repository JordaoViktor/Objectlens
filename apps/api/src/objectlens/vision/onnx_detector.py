"""ONNX Runtime YOLO detector with explicit provider probing and letterbox inversion."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from objectlens.core.errors import CapabilityUnavailableError
from objectlens.domain.models import RawDetection
from objectlens.domain.transforms import LetterboxTransform
from objectlens.vision.interfaces import DetectorCapabilities, DetectorConfig
from objectlens.vision.nms import decode_yolo_output

logger = logging.getLogger(__name__)


class OnnxDetector:
    def __init__(
        self,
        *,
        model_id: str,
        onnx_path: Path,
        labels: tuple[str, ...],
        provider_preference: str = "cpu",
        input_size: int = 640,
        nms_in_graph: bool = False,
        has_objectness: bool = False,
        family: str = "ultralytics-yolo",
    ) -> None:
        self.model_id = model_id
        self._onnx_path = onnx_path
        self._labels = labels
        self._provider_preference = provider_preference
        self._default_input_size = input_size
        self._nms_in_graph = nms_in_graph
        self._has_objectness = has_objectness
        self._family = family
        self._session: object | None = None
        self._input_name = ""
        self._output_name = ""
        self._provider = "CPUExecutionProvider"
        self._loaded = False
        self._input_size_fixed: int | None = None
        self._fallback_reason: str | None = None

    @property
    def runtime(self) -> str:
        if self._provider == "CoreMLExecutionProvider":
            return "onnx-coreml"
        return "onnx-cpu"

    @property
    def device(self) -> str:
        return "coreml" if self._provider == "CoreMLExecutionProvider" else "cpu"

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    def _build_session(self, providers: list[object]) -> object:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        return ort.InferenceSession(str(self._onnx_path), sess_options=options, providers=providers)

    def _probe_provider(self) -> list[object]:
        import onnxruntime as ort

        available = ort.get_available_providers()
        if self._provider_preference == "coreml":
            if "CoreMLExecutionProvider" in available:
                return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            raise CapabilityUnavailableError("CoreMLExecutionProvider requested but not available")
        return ["CPUExecutionProvider"]

    def load(self) -> None:
        if self._loaded:
            return
        if not self._onnx_path.is_file():
            raise CapabilityUnavailableError(f"ONNX artifact missing: {self._onnx_path}")
        try:
            providers = self._probe_provider()
            session = self._build_session(providers)
            self._warmup_session(session)
        except Exception as exc:
            if self._provider_preference == "coreml":
                self._fallback_reason = f"CoreML provider failed: {exc}"
                logger.warning(
                    "onnx_provider_fallback",
                    extra={"extra_fields": {"reason": str(exc)}},
                )
                session = self._build_session(["CPUExecutionProvider"])
                self._warmup_session(session)
                providers = ["CPUExecutionProvider"]
            else:
                raise CapabilityUnavailableError(f"Unable to load ONNX session: {exc}") from exc
        self._session = session
        inputs = session.get_inputs()  # type: ignore[attr-defined]
        outputs = session.get_outputs()  # type: ignore[attr-defined]
        if not inputs or not outputs:
            raise CapabilityUnavailableError("ONNX model has no inputs or outputs")
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        shape = inputs[0].shape
        if (
            len(shape) == 4
            and isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] == shape[3]
            and shape[2] > 0
        ):
            self._input_size_fixed = int(shape[2])
        providers_used = session.get_providers()  # type: ignore[attr-defined]
        self._provider = (
            "CoreMLExecutionProvider" if "CoreMLExecutionProvider" in providers_used else "CPUExecutionProvider"
        )
        self._loaded = True

    def _warmup_session(self, session: object) -> None:
        inputs = session.get_inputs()  # type: ignore[attr-defined]
        shape = list(inputs[0].shape)
        size = self._default_input_size
        if (
            len(shape) == 4
            and isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] == shape[3]
            and shape[2] > 0
        ):
            size = int(shape[2])
        dummy = np.zeros((1, 3, size, size), dtype=np.float32)
        session.run([self._output_name or session.get_outputs()[0].name], {inputs[0].name: dummy})  # type: ignore[attr-defined]

    def warmup(self, input_size: int) -> None:
        if not self._loaded:
            self.load()
        assert self._session is not None
        size = self._input_size_fixed or input_size
        dummy = np.zeros((1, 3, size, size), dtype=np.float32)
        self._session.run([self._output_name], {self._input_name: dummy})  # type: ignore[attr-defined]

    def preprocess(self, frame_bgr: np.ndarray, input_size: int) -> tuple[np.ndarray, LetterboxTransform]:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame must be HxWx3 BGR")
        height, width = frame_bgr.shape[:2]
        size = self._input_size_fixed or input_size
        transform = LetterboxTransform.compute(width, height, size)
        canvas = transform.apply(frame_bgr)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(tensor), transform

    def detect(self, frame_bgr: np.ndarray, config: DetectorConfig) -> list[RawDetection]:
        if not self._loaded:
            self.load()
        assert self._session is not None
        if self._input_size_fixed is not None and config.input_size != self._input_size_fixed:
            raise ValueError(f"ONNX model has fixed input {self._input_size_fixed}; requested {config.input_size}")
        tensor, transform = self.preprocess(frame_bgr, config.input_size)
        raw = self._session.run([self._output_name], {self._input_name: tensor})  # type: ignore[attr-defined]
        boxes, scores, cls_ids = decode_yolo_output(
            raw[0],
            input_size=transform.input_size,
            confidence_threshold=config.confidence,
            iou_threshold=config.iou,
            num_classes=len(self._labels),
            max_detections=config.max_detections,
            classes=config.classes,
            has_objectness=self._has_objectness,
            nms_in_graph=self._nms_in_graph,
        )
        output: list[RawDetection] = []
        for (x1, y1, x2, y2), score, cls_id in zip(boxes, scores, cls_ids, strict=False):
            if not np.isfinite([x1, y1, x2, y2, score]).all():
                continue
            idx = int(cls_id)
            if not 0 <= idx < len(self._labels):
                continue
            try:
                bbox = transform.invert_xyxy(float(x1), float(y1), float(x2), float(y2))
            except ValueError:
                continue
            output.append(
                RawDetection(
                    class_id=idx,
                    label=self._labels[idx],
                    confidence=float(min(max(score, 0.0), 1.0)),
                    bbox=bbox,
                )
            )
        return output[: config.max_detections]

    def capabilities(self) -> DetectorCapabilities:
        return DetectorCapabilities(
            model_id=self.model_id,
            family=self._family,
            runtime=self.runtime,
            device=self.device,
            labels=self._labels,
            ready=self._onnx_path.is_file(),
            reason=self._fallback_reason or ("not loaded yet" if not self._loaded else None),
        )

    def close(self) -> None:
        self._session = None
        self._loaded = False
