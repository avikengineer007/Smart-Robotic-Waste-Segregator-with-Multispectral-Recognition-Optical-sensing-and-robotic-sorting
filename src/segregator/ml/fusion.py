"""Weighted late fusion and ONNX/scikit-learn multispectral inference."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import joblib
import numpy as np

from segregator.config import MLConfig
from segregator.control.state_machine import ClassificationResult


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / np.sum(e)


def fuse_probabilities(
    classes: list[str],
    image_probs: dict[str, float] | None,
    spectral_probs: dict[str, float] | None,
    metal_triggered: bool,
    image_weight: float = 0.6,
    spectral_weight: float = 0.4,
    metal_boost: float = 0.35,
    confidence_threshold: float = 0.55,
) -> tuple[str, float, dict[str, float]]:
    """Combine image and spectral class probabilities with optional inductive metal boost."""
    fused: dict[str, float] = {}
    for c in classes:
        p_img = image_probs.get(c, 0.0) if image_probs else 0.0
        p_spec = spectral_probs.get(c, 0.0) if spectral_probs else 0.0

        if image_probs and spectral_probs:
            fused[c] = image_weight * p_img + spectral_weight * p_spec
        elif image_probs:
            fused[c] = p_img
        elif spectral_probs:
            fused[c] = p_spec
        else:
            fused[c] = 1.0 / len(classes)

    if metal_triggered and "metal" in fused:
        fused["metal"] += metal_boost

    total = sum(fused.values())
    if total > 0:
        fused = {k: v / total for k, v in fused.items()}

    best_class = max(fused, key=lambda k: fused[k])
    confidence = fused[best_class]
    if confidence < confidence_threshold and "other_reject" in fused:
        best_class = "other_reject"

    return best_class, confidence, fused


class MultispectralClassifier:
    """Runs ONNX image inference + scikit-learn spectral inference + late fusion."""

    def __init__(
        self,
        classes: list[str],
        ml_config: MLConfig,
        img_size: int = 224,
    ) -> None:
        self.classes = classes
        self.cfg = ml_config
        self.img_size = img_size
        self._ort_session = None
        self._spectral_model = None

        img_path = Path(ml_config.image_model_path)
        if img_path.exists():
            import onnxruntime as ort

            self._ort_session = ort.InferenceSession(
                str(img_path), providers=["CPUExecutionProvider"]
            )

        spec_path = Path(ml_config.spectral_model_path)
        if spec_path.exists():
            self._spectral_model = joblib.load(spec_path)

    def predict_image(self, frames: list[np.ndarray]) -> dict[str, float] | None:
        if self._ort_session is None or not frames:
            return None
        batch = []
        for f in frames:
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.img_size, self.img_size))
            arr = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)
            batch.append(arr)
        inp = np.stack(batch, axis=0)
        input_name = self._ort_session.get_inputs()[0].name
        logits = self._ort_session.run(None, {input_name: inp})[0]
        mean_logits = np.mean(logits, axis=0)
        probs = _softmax(mean_logits)
        return {c: float(probs[i]) for i, c in enumerate(self.classes) if i < len(probs)}

    def predict_spectral(self, spectra: list[np.ndarray]) -> dict[str, float] | None:
        if self._spectral_model is None or not spectra:
            return None
        mean_spec = np.mean(spectra, axis=0, keepdims=True)
        probs = self._spectral_model.predict_proba(mean_spec)[0]
        model_classes = list(self._spectral_model.classes_)
        return {
            c: float(probs[model_classes.index(c)]) if c in model_classes else 0.0
            for c in self.classes
        }

    def classify(
        self,
        frames: list[np.ndarray],
        spectra: list[np.ndarray],
        metal_triggered: bool,
    ) -> ClassificationResult:
        t0 = time.perf_counter()
        img_probs = self.predict_image(frames)
        spec_probs = self.predict_spectral(spectra)
        pred, conf, fused = fuse_probabilities(
            classes=self.classes,
            image_probs=img_probs,
            spectral_probs=spec_probs,
            metal_triggered=metal_triggered,
            image_weight=self.cfg.image_weight,
            spectral_weight=self.cfg.spectral_weight,
            metal_boost=self.cfg.metal_sensor_boost,
            confidence_threshold=self.cfg.confidence_threshold,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ClassificationResult(
            predicted_class=pred,
            confidence=conf,
            metal_triggered=metal_triggered,
            latency_ms=latency_ms,
            probabilities=fused,
        )
