"""Arm motion controller with joint limits and smooth speed-limited interpolation."""

from __future__ import annotations

import time
from typing import Sequence

from segregator.drivers.base import RoboticArmDriver


DEFAULT_POSES: dict[str, list[float]] = {
    "home": [90.0, 90.0, 90.0, 90.0, 90.0],
    "pick_above": [90.0, 60.0, 120.0, 90.0, 90.0],
    "pick": [90.0, 45.0, 135.0, 90.0, 90.0],
    "bin_plastic": [30.0, 60.0, 110.0, 90.0, 90.0],
    "bin_paper_cardboard": [60.0, 60.0, 110.0, 90.0, 90.0],
    "bin_metal": [120.0, 60.0, 110.0, 90.0, 90.0],
    "bin_glass": [150.0, 60.0, 110.0, 90.0, 90.0],
    "bin_other_reject": [170.0, 70.0, 100.0, 90.0, 90.0],
}


class MotionController:
    """Enforces joint limits and executes smooth, speed-limited servo trajectories."""

    def __init__(
        self,
        arm: RoboticArmDriver,
        joint_limits_deg: list[tuple[float, float]],
        max_speed_deg_per_s: float = 90.0,
        poses: dict[str, list[float]] | None = None,
        step_dt_s: float = 0.02,
    ) -> None:
        self.arm = arm
        self.joint_limits = joint_limits_deg
        self.max_speed = max_speed_deg_per_s
        self.poses = poses or dict(DEFAULT_POSES)
        self.step_dt_s = step_dt_s

    def clamp_joints(self, target_deg: Sequence[float]) -> list[float]:
        if len(target_deg) != len(self.joint_limits):
            raise ValueError(
                f"Expected {len(self.joint_limits)} joints, got {len(target_deg)}"
            )
        clamped: list[float] = []
        for angle, (lo, hi) in zip(target_deg, self.joint_limits):
            clamped.append(max(float(lo), min(float(hi), float(angle))))
        return clamped

    def move_to(self, target_deg: Sequence[float], speed_scale: float = 1.0) -> None:
        """Smoothly interpolate from current joints to target_deg within speed limits."""
        target = self.clamp_joints(target_deg)
        current = self.arm.get_joints()
        max_delta = max(abs(t - c) for t, c in zip(target, current))
        if max_delta < 1e-3:
            self.arm.set_joints(target)
            return

        effective_speed = max(1.0, self.max_speed * max(0.05, min(1.0, speed_scale)))
        duration_s = max_delta / effective_speed
        steps = max(1, int(duration_s / self.step_dt_s)) if self.step_dt_s > 0 else 1

        for i in range(1, steps + 1):
            alpha = i / steps
            # Smoothstep easing for gentle acceleration/deceleration
            smooth = alpha * alpha * (3.0 - 2.0 * alpha)
            interp = [c + (t - c) * smooth for c, t in zip(current, target)]
            self.arm.set_joints(interp)
            if self.step_dt_s > 0:
                time.sleep(self.step_dt_s)

    def move_to_pose(self, pose_name: str, speed_scale: float = 1.0) -> None:
        if pose_name not in self.poses:
            raise KeyError(f"Unknown arm pose: {pose_name}")
        self.move_to(self.poses[pose_name], speed_scale=speed_scale)

    def pick_and_place(self, target_class: str) -> None:
        """Execute pick from conveyor and place into the bin for target_class."""
        bin_pose = f"bin_{target_class}"
        if bin_pose not in self.poses:
            bin_pose = "bin_other_reject"

        self.arm.set_gripper(1.0)
        self.move_to_pose("pick_above")
        self.move_to_pose("pick", speed_scale=0.6)
        self.arm.set_gripper(0.0)
        self.move_to_pose("pick_above", speed_scale=0.7)
        self.move_to_pose(bin_pose)
        self.arm.set_gripper(1.0)
        self.move_to_pose("home")
