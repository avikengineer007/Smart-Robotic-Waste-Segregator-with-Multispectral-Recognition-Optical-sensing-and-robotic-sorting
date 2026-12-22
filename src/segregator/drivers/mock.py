"""Mock hardware drivers for laptop simulation and testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from segregator.drivers.base import (
    BinarySensorDriver,
    CameraDriver,
    ConveyorDriver,
    RoboticArmDriver,
    SpectralSensorDriver,
)


# Synthetic spectral signatures (18 channels) per waste class for realistic simulation
_MOCK_SPECTRA: dict[str, np.ndarray] = {
    "plastic": np.array(
        [0.15, 0.18, 0.22, 0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.42, 0.45, 0.48, 0.55, 0.65, 0.72, 0.68, 0.60, 0.52],
        dtype=np.float32,
    ),
    "paper_cardboard": np.array(
        [0.35, 0.40, 0.45, 0.50, 0.55, 0.58, 0.62, 0.65, 0.68, 0.70, 0.72, 0.73, 0.74, 0.75, 0.74, 0.72, 0.70, 0.68],
        dtype=np.float32,
    ),
    "metal": np.array(
        [0.70, 0.72, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79, 0.80, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89],
        dtype=np.float32,
    ),
    "glass": np.array(
        [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.21, 0.22, 0.22, 0.21, 0.20, 0.19, 0.18, 0.17, 0.16, 0.15, 0.14, 0.13],
        dtype=np.float32,
    ),
    "other_reject": np.array(
        [0.25, 0.24, 0.26, 0.23, 0.27, 0.25, 0.24, 0.26, 0.25, 0.24, 0.25, 0.26, 0.24, 0.25, 0.26, 0.25, 0.24, 0.25],
        dtype=np.float32,
    ),
}

_MOCK_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "plastic": (220, 140, 40),
    "paper_cardboard": (120, 170, 210),
    "metal": (190, 190, 195),
    "glass": (160, 220, 160),
    "other_reject": (90, 90, 130),
}


@dataclass
class SimulationWorld:
    """Shared mutable state for mock sensors in simulation mode."""

    current_item_class: str = "plastic"
    item_present: bool = False
    metal_detected: bool = False
    estop_active: bool = False
    noise_std: float = 0.02
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))

    def place_item(self, item_class: str, is_metal: bool | None = None) -> None:
        self.current_item_class = item_class
        self.item_present = True
        self.metal_detected = (item_class == "metal") if is_metal is None else is_metal

    def clear_item(self) -> None:
        self.item_present = False
        self.metal_detected = False


class MockCamera(CameraDriver):
    def __init__(self, world: SimulationWorld, width: int = 640, height: int = 480) -> None:
        self.world = world
        self.width = width
        self.height = height
        self.is_open = False

    def open(self) -> None:
        self.is_open = True

    def capture_frame(self) -> np.ndarray:
        if not self.is_open:
            raise RuntimeError("MockCamera is not open")
        frame = np.full((self.height, self.width, 3), 40, dtype=np.uint8)
        if self.world.item_present:
            color = _MOCK_COLORS_BGR.get(self.world.current_item_class, (128, 128, 128))
            y1, y2 = self.height // 4, 3 * self.height // 4
            x1, x2 = self.width // 4, 3 * self.width // 4
            frame[y1:y2, x1:x2] = color
        noise = self.world.rng.integers(-5, 6, size=frame.shape, dtype=np.int16)
        return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def close(self) -> None:
        self.is_open = False


class MockSpectralSensor(SpectralSensorDriver):
    def __init__(self, world: SimulationWorld) -> None:
        self.world = world
        self.is_open = False
        self.illumination_on = False

    def open(self) -> None:
        self.is_open = True

    def read_spectrum(self) -> np.ndarray:
        if not self.is_open:
            raise RuntimeError("MockSpectralSensor is not open")
        base = _MOCK_SPECTRA.get(self.world.current_item_class, _MOCK_SPECTRA["other_reject"])
        noise = self.world.rng.normal(0.0, self.world.noise_std, size=18).astype(np.float32)
        return np.clip(base + noise, 0.0, 1.0)

    def set_illumination(self, enabled: bool) -> None:
        self.illumination_on = enabled

    def close(self) -> None:
        self.is_open = False
        self.illumination_on = False


class MockBreakBeamSensor(BinarySensorDriver):
    def __init__(self, world: SimulationWorld) -> None:
        self.world = world

    def is_triggered(self) -> bool:
        return self.world.item_present


class MockInductiveSensor(BinarySensorDriver):
    def __init__(self, world: SimulationWorld) -> None:
        self.world = world

    def is_triggered(self) -> bool:
        return self.world.metal_detected


class MockEStop(BinarySensorDriver):
    def __init__(self, world: SimulationWorld) -> None:
        self.world = world

    def is_triggered(self) -> bool:
        return self.world.estop_active


class MockConveyor(ConveyorDriver):
    def __init__(self) -> None:
        self._running = False
        self.speed = 0.0
        self.forward = True

    def start(self, speed: float = 0.6, forward: bool = True) -> None:
        self.speed = max(0.0, min(1.0, speed))
        self.forward = forward
        self._running = self.speed > 0.0

    def stop(self) -> None:
        self._running = False
        self.speed = 0.0

    def is_running(self) -> bool:
        return self._running


class MockRoboticArm(RoboticArmDriver):
    def __init__(self, dof: int = 5) -> None:
        self.dof = dof
        self.enabled = False
        self._joints = [90.0] * dof
        self.gripper = 1.0

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def get_joints(self) -> list[float]:
        return list(self._joints)

    def set_joints(self, angles_deg: Sequence[float]) -> None:
        if not self.enabled:
            raise RuntimeError("MockRoboticArm is disabled")
        if len(angles_deg) != self.dof:
            raise ValueError(f"Expected {self.dof} joint angles, got {len(angles_deg)}")
        self._joints = [float(a) for a in angles_deg]

    def set_gripper(self, open_fraction: float) -> None:
        if not self.enabled:
            raise RuntimeError("MockRoboticArm is disabled")
        self.gripper = max(0.0, min(1.0, float(open_fraction)))
