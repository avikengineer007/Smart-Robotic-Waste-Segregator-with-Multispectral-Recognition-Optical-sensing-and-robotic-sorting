"""Abstract hardware interfaces for all swappable devices."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class CameraDriver(ABC):
    """Interface for Pi Camera or USB Camera."""

    @abstractmethod
    def open(self) -> None:
        """Initialize and open the camera."""

    @abstractmethod
    def capture_frame(self) -> np.ndarray:
        """Capture a single BGR image frame (H, W, 3) uint8."""

    @abstractmethod
    def close(self) -> None:
        """Release camera resources."""


class SpectralSensorDriver(ABC):
    """Interface for AS7265x 18-channel spectral sensor (410-940 nm)."""

    @abstractmethod
    def open(self) -> None:
        """Initialize the spectral sensor."""

    @abstractmethod
    def read_spectrum(self) -> np.ndarray:
        """Return 18-channel float32 array of raw/calibrated intensities."""

    @abstractmethod
    def set_illumination(self, enabled: bool) -> None:
        """Toggle the controlled hood LED illumination."""

    @abstractmethod
    def close(self) -> None:
        """Release sensor resources."""


class BinarySensorDriver(ABC):
    """Interface for digital sensors (break-beam, inductive proximity, e-stop)."""

    @abstractmethod
    def is_triggered(self) -> bool:
        """Return True when sensor is active/triggered."""


class ConveyorDriver(ABC):
    """Interface for DC conveyor motor."""

    @abstractmethod
    def start(self, speed: float = 0.6, forward: bool = True) -> None:
        """Start conveyor at normalized speed [0.0, 1.0]."""

    @abstractmethod
    def stop(self) -> None:
        """Immediately stop conveyor motor."""

    @abstractmethod
    def is_running(self) -> bool:
        """Return True if conveyor is currently moving."""


class RoboticArmDriver(ABC):
    """Interface for 4-6 DOF servo arm with gripper (PCA9685)."""

    @abstractmethod
    def enable(self) -> None:
        """Enable servo PWM outputs."""

    @abstractmethod
    def disable(self) -> None:
        """Disable servo PWM outputs (safe/limp state)."""

    @abstractmethod
    def get_joints(self) -> list[float]:
        """Return current joint angles in degrees."""

    @abstractmethod
    def set_joints(self, angles_deg: Sequence[float]) -> None:
        """Set target joint angles in degrees."""

    @abstractmethod
    def set_gripper(self, open_fraction: float) -> None:
        """Set gripper opening: 0.0 (closed) to 1.0 (fully open)."""
