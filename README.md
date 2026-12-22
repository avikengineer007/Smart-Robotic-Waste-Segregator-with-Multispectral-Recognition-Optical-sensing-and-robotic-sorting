# Smart Robotic Waste Segregator with Multispectral Recognition

Software for a tabletop waste-sorting system that detects items on a conveyor, classifies them using RGB imaging + 18-channel multispectral sensing (AS7265x, 410–940 nm) + inductive metal detection, and sorts them with a 4–6 DOF robotic arm into:
- `plastic`
- `paper_cardboard`
- `metal`
- `glass`
- `other_reject`

## Setup (Laptop Simulation Mode)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -v
```

For PyTorch image model training (`MobileNetV3-Small` -> ONNX):
```bash
pip install -e ".[train,dev]"
```

## Wiring Table (Raspberry Pi 5)

| Device | Interface | Default Pin / Address |
| :--- | :--- | :--- |
| AS7265x Spectral Sensor | I2C1 | `0x49` (SDA=GPIO2, SCL=GPIO3) |
| PCA9685 Servo Driver | I2C1 | `0x40` (5-DOF + gripper on ch 0–5) |
| IR Break-Beam Sensor | GPIO Input | `GPIO 17` (pull-up, active-low) |
| Inductive Proximity Sensor | GPIO Input | `GPIO 27` (pull-up, active-low) |
| Physical Emergency Stop | GPIO Input | `GPIO 22` (cuts motor/servo power) |
| DC Conveyor Motor Driver | GPIO PWM + Dir | `GPIO 18` (PWM), `GPIO 23` (DIR) |
| Pi Camera / USB Camera | CSI / USB | `device_index: 0` |

## Calibration Steps
1. **Spectral Dark Reference**: Close the hood with illumination OFF, capture 10 readings, save as `dark` in `config/calibration/spectral_ref.yaml`.
2. **Spectral White Reference**: Place a PTFE/Spectralon white target under the hood with illumination ON, capture 10 readings, save as `white`.
3. **Arm Bin Poses**: Jog the arm to `home`, `pick_above`, `pick`, and each `bin_<class>` pose, and record joint angles in `config/calibration/arm_poses.yaml`.

## What Is Untested on Physical Hardware
- All `real.py` drivers (`OpenCVCameraDriver`, `AS7265xSpectralDriver`, `GPIOBinarySensor`, `GPIOConveyorDriver`, `PCA9685ArmDriver`) were written against standard Raspberry Pi 5 / CircuitPython / `gpiozero` APIs and have **not** been executed on physical hardware.
- Physical conveyor timing, break-beam debounce, and arm pick/place repeatability require on-bench tuning.
