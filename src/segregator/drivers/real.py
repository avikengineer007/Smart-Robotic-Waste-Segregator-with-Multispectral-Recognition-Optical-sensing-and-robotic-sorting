"""Real Raspberry Pi 5 hardware drivers (untested on physical hardware until deployment)."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from segregator.drivers.base import (
    BinarySensorDriver,
    CameraDriver,
    ConveyorDriver,
    RoboticArmDriver,
    SpectralSensorDriver,
)


class OpenCVCameraDriver(CameraDriver):
    """USB or V4L2 camera driver via OpenCV."""

    def __init__(self, device_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.device_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera index {self.device_index}")

    def capture_frame(self) -> np.ndarray:
        if self._cap is None:
            raise RuntimeError("Camera not opened")
        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame from camera")
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class AS7265xSpectralDriver(SpectralSensorDriver):
    """I2C driver for SparkFun/AMS AS7265x 18-channel spectral sensor."""

    def __init__(self, i2c_bus: int = 1) -> None:
        self.i2c_bus = i2c_bus
        self._sensor = None

    def open(self) -> None:
        try:
            import qwiic_as7265x  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Install qwiic-as7265x on Raspberry Pi to use AS7265x") from exc
        self._sensor = qwiic_as7265x.QwiicAS7265x()
        if not self._sensor.begin():
            raise RuntimeError("AS7265x not detected on I2C bus")

    def read_spectrum(self) -> np.ndarray:
        if self._sensor is None:
            raise RuntimeError("AS7265x not opened")
        self._sensor.take_measurements()
        vals = [
            self._sensor.get_calibrated_a(), self._sensor.get_calibrated_b(),
            self._sensor.get_calibrated_c(), self._sensor.get_calibrated_d(),
            self._sensor.get_calibrated_e(), self._sensor.get_calibrated_f(),
            self._sensor.get_calibrated_g(), self._sensor.get_calibrated_h(),
            self._sensor.get_calibrated_r(), self._sensor.get_calibrated_i(),
            self._sensor.get_calibrated_s(), self._sensor.get_calibrated_j(),
            self._sensor.get_calibrated_t(), self._sensor.get_calibrated_u(),
            self._sensor.get_calibrated_v(), self._sensor.get_calibrated_w(),
            self._sensor.get_calibrated_k(), self._sensor.get_calibrated_l(),
        ]
        return np.array(vals, dtype=np.float32)

    def set_illumination(self, enabled: bool) -> None:
        if self._sensor is not None:
            if enabled:
                self._sensor.enable_bulb(0)
            else:
                self._sensor.disable_bulb(0)

    def close(self) -> None:
        self.set_illumination(False)
        self._sensor = None


class GPIOBinarySensor(BinarySensorDriver):
    """GPIO input sensor using gpiozero (break-beam, inductive, e-stop)."""

    def __init__(self, pin: int, pull_up: bool = True, active_low: bool = True) -> None:
        try:
            from gpiozero import DigitalInputDevice  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Install gpiozero on Raspberry Pi for GPIO sensors") from exc
        self._dev = DigitalInputDevice(pin, pull_up=pull_up)
        self._active_low = active_low

    def is_triggered(self) -> bool:
        val = bool(self._dev.value)
        return (not val) if self._active_low else val


class GPIOConveyorDriver(ConveyorDriver):
    """DC conveyor motor driver using gpiozero PWMOutputDevice + DigitalOutputDevice."""

    def __init__(self, pwm_pin: int, dir_pin: int) -> None:
        try:
            from gpiozero import DigitalOutputDevice, PWMOutputDevice  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Install gpiozero on Raspberry Pi for conveyor control") from exc
        self._pwm = PWMOutputDevice(pwm_pin)
        self._dir = DigitalOutputDevice(dir_pin)
        self._running = False

    def start(self, speed: float = 0.6, forward: bool = True) -> None:
        self._dir.value = 1 if forward else 0
        self._pwm.value = max(0.0, min(1.0, speed))
        self._running = speed > 0.0

    def stop(self) -> None:
        self._pwm.value = 0.0
        self._running = False

    def is_running(self) -> bool:
        return self._running


class PCA9685ArmDriver(RoboticArmDriver):
    """PCA9685 16-channel I2C servo driver for 4-6 DOF arm + gripper."""

    def __init__(self, dof: int = 5, gripper_channel: int = 5, address: int = 0x40) -> None:
        self.dof = dof
        self.gripper_channel = gripper_channel
        self.address = address
        self._kit = None
        self._joints = [90.0] * dof
        self._enabled = False

    def enable(self) -> None:
        if self._kit is None:
            try:
                from adafruit_servokit import ServoKit  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("Install adafruit-circuitpython-servokit on Pi") from exc
            self._kit = ServoKit(channels=16, address=self.address)
        self._enabled = True

    def disable(self) -> None:
        if self._kit is not None:
            for ch in range(self.dof):
                self._kit.servo[ch].angle = None
            self._kit.servo[self.gripper_channel].angle = None
        self._enabled = False

    def get_joints(self) -> list[float]:
        return list(self._joints)

    def set_joints(self, angles_deg: Sequence[float]) -> None:
        if not self._enabled or self._kit is None:
            raise RuntimeError("PCA9685ArmDriver is disabled")
        for ch, angle in enumerate(angles_deg):
            self._kit.servo[ch].angle = float(angle)
            self._joints[ch] = float(angle)

    def set_gripper(self, open_fraction: float) -> None:
        if not self._enabled or self._kit is None:
            raise RuntimeError("PCA9685ArmDriver is disabled")
        angle = 180.0 * max(0.0, min(1.0, open_fraction))
        self._kit.servo[self.gripper_channel].angle = angle
