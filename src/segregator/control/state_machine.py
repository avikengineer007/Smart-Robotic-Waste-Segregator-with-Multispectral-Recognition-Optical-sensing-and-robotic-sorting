"""End-to-end state machine for the smart waste segregator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable

import numpy as np

from segregator.config import AppConfig
from segregator.control.motion import MotionController
from segregator.drivers.base import (
    BinarySensorDriver,
    CameraDriver,
    ConveyorDriver,
    RoboticArmDriver,
    SpectralSensorDriver,
)


class SystemState(Enum):
    IDLE = auto()
    CONVEYING = auto()
    DETECTED = auto()
    SENSING = auto()
    CLASSIFYING = auto()
    SORTING = auto()
    FAULT = auto()
    ESTOP = auto()


@dataclass
class ClassificationResult:
    predicted_class: str
    confidence: float
    metal_triggered: bool
    latency_ms: float
    probabilities: dict[str, float] = field(default_factory=dict)


ClassifierFn = Callable[[list[np.ndarray], list[np.ndarray], bool], ClassificationResult]


def _default_heuristic_classifier(
    frames: list[np.ndarray],
    spectra: list[np.ndarray],
    metal_triggered: bool,
) -> ClassificationResult:
    """Fallback heuristic classifier used in Phase 2 simulation before ML models are loaded."""
    if metal_triggered:
        return ClassificationResult(
            predicted_class="metal",
            confidence=0.95,
            metal_triggered=True,
            latency_ms=2.0,
            probabilities={"metal": 0.95, "other_reject": 0.05},
        )
    mean_spec = np.mean(spectra, axis=0)
    # Simple spectral heuristic matching mock signatures
    if float(mean_spec[-4:].mean()) > 0.60 and float(mean_spec[0]) < 0.25:
        cls = "plastic"
    elif float(mean_spec[:4].mean()) > 0.30 and float(mean_spec[8:12].mean()) > 0.65:
        cls = "paper_cardboard"
    elif float(mean_spec.max()) < 0.30:
        cls = "glass"
    else:
        cls = "other_reject"
    return ClassificationResult(
        predicted_class=cls,
        confidence=0.80,
        metal_triggered=False,
        latency_ms=2.0,
        probabilities={cls: 0.80, "other_reject": 0.20},
    )


class SegregatorStateMachine:
    """Coordinates conveyor, sensors, classification, and robotic sorting with safety interlocks."""

    def __init__(
        self,
        config: AppConfig,
        camera: CameraDriver,
        spectral: SpectralSensorDriver,
        break_beam: BinarySensorDriver,
        inductive: BinarySensorDriver,
        estop: BinarySensorDriver,
        conveyor: ConveyorDriver,
        arm: RoboticArmDriver,
        motion: MotionController,
        classifier: ClassifierFn | None = None,
    ) -> None:
        self.config = config
        self.camera = camera
        self.spectral = spectral
        self.break_beam = break_beam
        self.inductive = inductive
        self.estop = estop
        self.conveyor = conveyor
        self.arm = arm
        self.motion = motion
        self.classifier = classifier or _default_heuristic_classifier

        self.state = SystemState.IDLE
        self.last_result: ClassificationResult | None = None
        self.last_error: str | None = None
        self.bin_counts: dict[str, int] = {c: 0 for c in config.system.classes}

    def check_estop(self) -> bool:
        if self.estop.is_triggered():
            self.conveyor.stop()
            self.arm.disable()
            self.state = SystemState.ESTOP
            self.last_error = "Emergency stop triggered"
            return True
        return False

    def start(self) -> None:
        if self.state == SystemState.ESTOP:
            raise RuntimeError("Cannot start while in ESTOP; call reset_estop() first.")
        if self.state == SystemState.FAULT:
            raise RuntimeError("Cannot start while in FAULT; call clear_fault() first.")
        self.camera.open()
        self.spectral.open()
        self.arm.enable()
        self.motion.move_to_pose("home")
        self.conveyor.start(self.config.conveyor.default_speed)
        self.state = SystemState.CONVEYING

    def stop(self) -> None:
        self.conveyor.stop()
        self.arm.disable()
        self.spectral.set_illumination(False)
        if self.state not in (SystemState.ESTOP, SystemState.FAULT):
            self.state = SystemState.IDLE

    def reset_estop(self) -> None:
        if self.estop.is_triggered():
            raise RuntimeError("Physical E-Stop is still active")
        self.last_error = None
        self.state = SystemState.IDLE

    def clear_fault(self) -> None:
        self.last_error = None
        self.state = SystemState.IDLE

    def step(self) -> SystemState:
        """Run one iteration of the state machine."""
        if self.check_estop():
            return self.state

        if self.state in (SystemState.IDLE, SystemState.FAULT, SystemState.ESTOP):
            return self.state

        try:
            if self.state == SystemState.CONVEYING:
                if self.break_beam.is_triggered():
                    self.conveyor.stop()
                    self.state = SystemState.DETECTED
                return self.state

            if self.state == SystemState.DETECTED:
                self.state = SystemState.SENSING
                return self.state

            if self.state == SystemState.SENSING:
                t0 = time.perf_counter()
                self.spectral.set_illumination(True)
                frames = [
                    self.camera.capture_frame()
                    for _ in range(self.config.camera.frames_per_capture)
                ]
                spectra = [
                    self.spectral.read_spectrum()
                    for _ in range(self.config.spectral.readings_per_capture)
                ]
                self.spectral.set_illumination(False)
                metal = self.inductive.is_triggered()

                self.state = SystemState.CLASSIFYING
                result = self.classifier(frames, spectra, metal)
                if result.confidence < self.config.ml.confidence_threshold:
                    result.predicted_class = "other_reject"
                result.latency_ms = (time.perf_counter() - t0) * 1000.0
                self.last_result = result

                self.state = SystemState.SORTING
                self.motion.pick_and_place(result.predicted_class)
                self.bin_counts[result.predicted_class] = (
                    self.bin_counts.get(result.predicted_class, 0) + 1
                )

                if not self.check_estop():
                    self.conveyor.start(self.config.conveyor.default_speed)
                    self.state = SystemState.CONVEYING
                return self.state

        except Exception as exc:
            self.conveyor.stop()
            self.arm.disable()
            self.spectral.set_illumination(False)
            self.last_error = str(exc)
            self.state = SystemState.FAULT

        return self.state
