"""Phase 2 tests: end-to-end simulation state machine, motion limits, and e-stop."""

import pytest

from segregator.config import load_config
from segregator.control.motion import MotionController
from segregator.control.state_machine import SegregatorStateMachine, SystemState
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


def _make_sim():
    cfg = load_config("config/default.yaml")
    world = SimulationWorld()
    cam = MockCamera(world, width=160, height=120)
    spec = MockSpectralSensor(world)
    beam = MockBreakBeamSensor(world)
    metal = MockInductiveSensor(world)
    estop = MockEStop(world)
    conveyor = MockConveyor()
    arm = MockRoboticArm(dof=cfg.arm.dof)
    motion = MotionController(
        arm=arm,
        joint_limits_deg=cfg.arm.joint_limits_deg,
        max_speed_deg_per_s=cfg.arm.max_speed_deg_per_s,
        step_dt_s=0.0,  # fast in unit tests
    )
    sm = SegregatorStateMachine(
        config=cfg,
        camera=cam,
        spectral=spec,
        break_beam=beam,
        inductive=metal,
        estop=estop,
        conveyor=conveyor,
        arm=arm,
        motion=motion,
    )
    return world, sm, conveyor, arm


def test_end_to_end_sorting_cycle():
    world, sm, conveyor, _ = _make_sim()
    sm.start()
    assert sm.state == SystemState.CONVEYING
    assert conveyor.is_running()

    world.place_item("metal")
    sm.step()  # CONVEYING -> DETECTED
    assert sm.state == SystemState.DETECTED
    assert not conveyor.is_running()

    sm.step()  # DETECTED -> SENSING
    assert sm.state == SystemState.SENSING

    sm.step()  # SENSING -> CLASSIFYING -> SORTING -> CONVEYING
    assert sm.state == SystemState.CONVEYING
    assert sm.last_result is not None
    assert sm.last_result.predicted_class == "metal"
    assert sm.bin_counts["metal"] == 1


def test_estop_halts_system_and_requires_manual_reset():
    world, sm, conveyor, arm = _make_sim()
    sm.start()
    world.estop_active = True

    sm.step()
    assert sm.state == SystemState.ESTOP
    assert not conveyor.is_running()
    assert not arm.enabled

    with pytest.raises(RuntimeError):
        sm.start()

    world.estop_active = False
    sm.reset_estop()
    assert sm.state == SystemState.IDLE
    sm.start()
    assert sm.state == SystemState.CONVEYING


def test_joint_limits_clamped():
    _, _, _, arm = _make_sim()
    arm.enable()
    motion = MotionController(
        arm=arm,
        joint_limits_deg=[(0, 180), (15, 165), (15, 165), (0, 180), (0, 180)],
        step_dt_s=0.0,
    )
    clamped = motion.clamp_joints([-10, 5, 200, 90, 90])
    assert clamped == [0.0, 15.0, 165.0, 90.0, 90.0]
