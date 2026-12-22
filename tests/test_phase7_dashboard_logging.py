"""Phase 7 tests: SQLite logger and FastAPI dashboard endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from segregator.config import load_config
from segregator.control.motion import MotionController
from segregator.control.state_machine import SegregatorStateMachine
from segregator.dashboard.app import create_app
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
from segregator.storage.logger import SQLiteLogger


def _make_sim():
    cfg = load_config("config/default.yaml")
    world = SimulationWorld()
    arm = MockRoboticArm(dof=cfg.arm.dof)
    motion = MotionController(
        arm=arm,
        joint_limits_deg=cfg.arm.joint_limits_deg,
        max_speed_deg_per_s=cfg.arm.max_speed_deg_per_s,
        step_dt_s=0.0,
    )
    return SegregatorStateMachine(
        config=cfg,
        camera=MockCamera(world, width=160, height=120),
        spectral=MockSpectralSensor(world),
        break_beam=MockBreakBeamSensor(world),
        inductive=MockInductiveSensor(world),
        estop=MockEStop(world),
        conveyor=MockConveyor(),
        arm=arm,
        motion=motion,
    )


def test_sqlite_logger_and_dashboard(tmp_path: Path):
    sm = _make_sim()
    logger = SQLiteLogger(tmp_path / "test.db")
    app = create_app(sm, logger)
    client = TestClient(app)

    r = client.get("/status")
    assert r.status_code == 200
    assert r.json()["state"] == "IDLE"

    r = client.post("/start")
    assert r.status_code == 200
    assert r.json()["state"] == "CONVEYING"

    r = client.post("/override/plastic")
    assert r.status_code == 200
    assert r.json()["bin_counts"]["plastic"] == 1

    r = client.get("/logs")
    assert r.status_code == 200
    events = r.json()
    assert len(events) == 1
    assert events[0]["predicted_class"] == "plastic"
    assert events[0]["result"] == "manual_override"

    r = client.post("/stop")
    assert r.status_code == 200
    assert r.json()["state"] == "IDLE"
