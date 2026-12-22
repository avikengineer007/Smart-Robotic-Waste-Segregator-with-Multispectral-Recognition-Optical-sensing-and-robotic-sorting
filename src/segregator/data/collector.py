"""Synchronized data collection tool saving image + spectrum + metal + label + object_id."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from segregator.drivers.base import BinarySensorDriver, CameraDriver, SpectralSensorDriver


@dataclass
class SampleRecord:
    sample_id: str
    object_id: str
    label: str
    image_path: str
    spectrum: list[float]
    metal_triggered: bool
    timestamp: float


class DataCollector:
    """Captures synchronized camera frames, spectral readings, and inductive sensor state."""

    def __init__(
        self,
        output_dir: str | Path,
        camera: CameraDriver,
        spectral: SpectralSensorDriver,
        inductive: BinarySensorDriver,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.manifest_path = self.output_dir / "manifest.jsonl"
        self.camera = camera
        self.spectral = spectral
        self.inductive = inductive
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)

    def capture_sample(
        self,
        label: str,
        object_id: str,
        n_frames: int = 1,
        n_spectra: int = 3,
    ) -> list[SampleRecord]:
        """Capture one or more synchronized samples for a physical object."""
        label_dir = self.images_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)

        self.spectral.set_illumination(True)
        try:
            spectra = [self.spectral.read_spectrum() for _ in range(max(1, n_spectra))]
            mean_spectrum = np.mean(spectra, axis=0).astype(float).tolist()
            metal = self.inductive.is_triggered()

            records: list[SampleRecord] = []
            for _ in range(max(1, n_frames)):
                frame = self.camera.capture_frame()
                sample_id = uuid.uuid4().hex[:12]
                img_rel = Path("images") / label / f"{sample_id}.png"
                img_abs = self.output_dir / img_rel
                cv2.imwrite(str(img_abs), frame)

                rec = SampleRecord(
                    sample_id=sample_id,
                    object_id=object_id,
                    label=label,
                    image_path=img_rel.as_posix(),
                    spectrum=mean_spectrum,
                    metal_triggered=metal,
                    timestamp=time.time(),
                )
                with self.manifest_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(rec)) + "\n")
                records.append(rec)
            return records
        finally:
            self.spectral.set_illumination(False)


def load_manifest(dataset_dir: str | Path) -> list[SampleRecord]:
    """Load all SampleRecords from manifest.jsonl."""
    manifest_path = Path(dataset_dir) / "manifest.jsonl"
    if not manifest_path.exists():
        return []
    records: list[SampleRecord] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(SampleRecord(**json.loads(line)))
    return records
