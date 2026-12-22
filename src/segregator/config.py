"""Configuration loader and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class SystemConfig(BaseModel):
    mode: Literal["mock", "real"] = "mock"
    log_db_path: str = "data/segregator.db"
    classes: list[str] = Field(
        default_factory=lambda: [
            "plastic",
            "paper_cardboard",
            "metal",
            "glass",
            "other_reject",
        ]
    )


class CameraConfig(BaseModel):
    device_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    frames_per_capture: int = 3


class SpectralConfig(BaseModel):
    i2c_bus: int = 1
    integration_time_ms: int = 50
    gain: int = 16
    readings_per_capture: int = 3
    wavelengths_nm: list[int] = Field(
        default_factory=lambda: [
            410, 435, 460, 485, 510, 535, 560, 585, 610,
            645, 680, 705, 730, 760, 810, 860, 900, 940,
        ]
    )
    calibration_file: str = "config/calibration/spectral_ref.yaml"


class SensorsConfig(BaseModel):
    break_beam_gpio: int = 17
    inductive_metal_gpio: int = 27
    estop_gpio: int = 22
    poll_interval_s: float = 0.02
    sensing_timeout_s: float = 5.0


class ConveyorConfig(BaseModel):
    pwm_gpio: int = 18
    dir_gpio: int = 23
    default_speed: float = Field(default=0.6, ge=0.0, le=1.0)


class ArmConfig(BaseModel):
    i2c_bus: int = 1
    pca9685_address: int = 0x40
    dof: int = 5
    gripper_channel: int = 5
    joint_limits_deg: list[tuple[float, float]] = Field(
        default_factory=lambda: [(0, 180), (15, 165), (15, 165), (0, 180), (0, 180)]
    )
    max_speed_deg_per_s: float = 90.0
    poses_file: str = "config/calibration/arm_poses.yaml"


class MLConfig(BaseModel):
    image_model_path: str = "models/image_classifier.onnx"
    spectral_model_path: str = "models/spectral_classifier.joblib"
    image_weight: float = 0.6
    spectral_weight: float = 0.4
    metal_sensor_boost: float = 0.35
    confidence_threshold: float = 0.55


class DashboardConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class AppConfig(BaseModel):
    system: SystemConfig = Field(default_factory=SystemConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    spectral: SpectralConfig = Field(default_factory=SpectralConfig)
    sensors: SensorsConfig = Field(default_factory=SensorsConfig)
    conveyor: ConveyorConfig = Field(default_factory=ConveyorConfig)
    arm: ArmConfig = Field(default_factory=ArmConfig)
    ml: MLConfig = Field(default_factory=MLConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)


def load_config(path: str | Path = "config/default.yaml") -> AppConfig:
    """Load and validate configuration from a YAML file."""
    p = Path(path)
    if not p.exists():
        return AppConfig()
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AppConfig.model_validate(raw)
