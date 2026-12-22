"""Phase 1 tests: config loading and mock hardware drivers."""

import numpy as np
import pytest

from segregator.config import AppConfig, load_config
from segregator.drivers.mock import (
    MockBreakBeamSensor,
    MockCamera,
    MockConveyor,
    MockEStop,
    MockInductiveSensor,
    MockRoboticArm,
    MockSpectralSensor,
    SimulationWorld,
)


def test_load_default_config():
    cfg = load_config("config/default.yaml")
    assert isinstance(cfg, AppConfig)
    assert cfg.system.mode == "mock"
    assert len(cfg.spectral.wavelengths_nm) == 18
    assert len(cfg.system.classes) == 5


def test_mock_camera_and_spectral():
    world = SimulationWorld()
    cam = MockCamera(world, width=320, height=240)
    spec = MockSpectralSensor(world)

    cam.open()
    spec.open()
    spec.set_illumination(True)
    world.place_item("metal")

    frame = cam.capture_frame()
    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8

    spectrum = spec.read_spectrum()
    assert spectrum.shape == (18,)
    assert np.all((spectrum >= 0.0) & (spectrum <= 1.0))

    cam.close()
    spec.close()


def test_mock_sensors_and_conveyor():
    world = SimulationWorld()
    beam = MockBreakBeamSensor(world)
    metal = MockInductiveSensor(world)
    estop = MockEStop(world)
    conveyor = MockConveyor()

    assert not beam.is_triggered()
    assert not metal.is_triggered()
    assert not estop.is_triggered()

    world.place_item("metal")
    assert beam.is_triggered()
    assert metal.is_triggered()

    conveyor.start(0.7)
    assert conveyor.is_running()
    conveyor.stop()
    assert not conveyor.is_running()


def test_mock_arm_limits_and_enable():
    arm = MockRoboticArm(dof=5)
    with pytest.raises(RuntimeError):
        arm.set_joints([90, 90, 90, 90, 90])

    arm.enable()
    arm.set_joints([45, 60, 120, 90, 90])
    assert arm.get_joints() == [45.0, 60.0, 120.0, 90.0, 90.0]

    arm.set_gripper(0.0)
    assert arm.gripper == 0.0
    arm.disable()
    assert not arm.enabled
