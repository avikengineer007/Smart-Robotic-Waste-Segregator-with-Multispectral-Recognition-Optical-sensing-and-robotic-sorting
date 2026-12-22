"""Phase 6 tests: spectral dark/white reference calibration."""

from pathlib import Path

import numpy as np

from segregator.calibration.spectral import SpectralReference


def test_spectral_dark_white_calibration_and_yaml(tmp_path: Path):
    dark = np.full(18, 0.1, dtype=np.float32)
    white = np.full(18, 0.9, dtype=np.float32)
    ref = SpectralReference(dark=dark, white=white)

    raw = np.full(18, 0.5, dtype=np.float32)
    norm = ref.normalize(raw)
    assert np.allclose(norm, 0.5, atol=1e-5)

    cal_path = tmp_path / "spectral_ref.yaml"
    ref.save(cal_path)
    loaded = SpectralReference.load(cal_path)
    assert np.allclose(loaded.dark, dark)
    assert np.allclose(loaded.white, white)
