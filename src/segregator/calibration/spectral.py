"""Dark and white reference calibration for 18-channel AS7265x spectral data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass
class SpectralReference:
    dark: np.ndarray
    white: np.ndarray

    def normalize(self, raw: np.ndarray) -> np.ndarray:
        """Apply (raw - dark) / (white - dark) clipped to [0.0, 1.0]."""
        denom = np.maximum(self.white - self.dark, 1e-6)
        cal = (raw - self.dark) / denom
        return np.clip(cal, 0.0, 1.0).astype(np.float32)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "dark": self.dark.astype(float).tolist(),
            "white": self.white.astype(float).tolist(),
        }
        with p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(data, f)

    @classmethod
    def load(cls, path: str | Path) -> SpectralReference:
        with Path(path).open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(
            dark=np.array(data["dark"], dtype=np.float32),
            white=np.array(data["white"], dtype=np.float32),
        )
