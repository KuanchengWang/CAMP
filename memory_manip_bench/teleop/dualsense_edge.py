"""DualSense Edge gamepad controller for robosuite teleoperation."""

import os
import numpy as np
import pygame

from robosuite.devices import Device

# ── pygame button indices (macOS / SDL2, DualSense via USB or BT) ──────────
BTN_CROSS    = 0   # X  — gripper toggle
BTN_CIRCLE   = 1
BTN_SQUARE   = 2
BTN_TRIANGLE = 3
BTN_CREATE   = 4   # Create / Share
BTN_PS       = 5
BTN_OPTIONS  = 6   # Options — end episode
BTN_L3       = 7
BTN_R3       = 8
BTN_L1       = 9
BTN_R1       = 10
BTN_DPAD_UP  = 11
BTN_DPAD_DN  = 12
BTN_DPAD_L   = 13
BTN_DPAD_R   = 14

# ── pygame axis indices ────────────────────────────────────────────────────
AXIS_LX = 0   # left  stick X  (-1 left,  +1 right)
AXIS_LY = 1   # left  stick Y  (-1 up,    +1 down)
AXIS_RX = 2   # right stick X  (-1 left,  +1 right)
AXIS_RY = 3   # right stick Y  (-1 up,    +1 down)
AXIS_L2 = 4   # L2 trigger     (-1 idle,  +1 full)
AXIS_R2 = 5   # R2 trigger     (-1 idle,  +1 full)


class DualSenseEdge(Device):
    """
    DualSense Edge gamepad teleoperation device.

    Control mapping
    ---------------
    Left  stick X / Y   →  robot X / Y translation
    R2 / L2 triggers    →  Z up / down
    Right stick X       →  yaw
    Right stick Y       →  pitch
    L1 / R1             →  roll left / right
    Cross (X)           →  toggle gripper
    Options             →  end episode (reset signal)

    Args:
        env              : robosuite environment
        pos_sensitivity  : multiplier on translation output (default 1.0)
        rot_sensitivity  : multiplier on rotation output    (default 1.0)
        deadzone         : stick dead-zone radius as fraction of range (default 0.08)
        joystick_index   : pygame joystick index; 0 = first detected controller
    """

    def __init__(self, env, pos_sensitivity=1.0, rot_sensitivity=1.0,
                 deadzone=0.08, joystick_index=0, reverse_xy=False,
                 no_rotation=False, yaw_only=False):
        super().__init__(env)
        self.pos_sensitivity = pos_sensitivity
        self.rot_sensitivity = rot_sensitivity
        self.deadzone = deadzone
        self._xy_sign = -1.0 if reverse_xy else 1.0
        self._no_rotation = no_rotation
        self._yaw_only = yaw_only and not no_rotation

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        pygame.init()
        pygame.joystick.init()

        n = pygame.joystick.get_count()
        if n == 0:
            raise RuntimeError(
                "No gamepad detected. Connect DualSense Edge and retry."
            )
        self.joystick = pygame.joystick.Joystick(joystick_index)
        self.joystick.init()
        print(f"[DualSenseEdge] Connected: {self.joystick.get_name()}")
        self._print_controls()
        self._reset_internal_state()

    # ── internal state ─────────────────────────────────────────────────────

    def _reset_internal_state(self):
        super()._reset_internal_state()
        self._grasp = False
        self._reset_state = 0
        self._prev_cross = False
        self._prev_options = False

    def _dz(self, v):
        """Apply dead zone and rescale so the boundary maps to exactly 0."""
        if abs(v) < self.deadzone:
            return 0.0
        sign = 1.0 if v > 0 else -1.0
        return sign * (abs(v) - self.deadzone) / (1.0 - self.deadzone)

    @staticmethod
    def _trigger(raw):
        """Convert trigger axis [-1, +1] → [0, 1]."""
        return (raw + 1.0) / 2.0

    @staticmethod
    def _print_controls():
        print("\n" + "=" * 52)
        print("  DualSense Edge — Teleoperation Controls")
        print("=" * 52)
        print("  Left  stick X / Y   →  XY translation")
        print("  R2 / L2             →  Z up / down")
        print("  Right stick X       →  Yaw")
        print("  Right stick Y       →  Pitch")
        print("  L1 / R1             →  Roll")
        print("  Cross  (X)          →  Toggle gripper")
        print("  Options             →  End episode / reset")
        print("=" * 52 + "\n")

    # ── Device interface ───────────────────────────────────────────────────

    def start_control(self):
        self._reset_internal_state()

    def get_controller_state(self):
        pygame.event.pump()

        # axes
        lx = self._dz(self.joystick.get_axis(AXIS_LX))
        ly = self._dz(self.joystick.get_axis(AXIS_LY))
        rx = self._dz(self.joystick.get_axis(AXIS_RX))
        ry = self._dz(self.joystick.get_axis(AXIS_RY))
        l2 = self._trigger(self.joystick.get_axis(AXIS_L2))
        r2 = self._trigger(self.joystick.get_axis(AXIS_R2))

        # buttons
        cross   = bool(self.joystick.get_button(BTN_CROSS))
        options = bool(self.joystick.get_button(BTN_OPTIONS))
        l1      = bool(self.joystick.get_button(BTN_L1))
        r1      = bool(self.joystick.get_button(BTN_R1))

        # gripper toggle on rising edge of Cross
        if cross and not self._prev_cross:
            self._grasp = not self._grasp
            print(f"[DualSenseEdge] Gripper {'CLOSE' if self._grasp else 'OPEN'}")
        self._prev_cross = cross

        # reset signal on rising edge of Options; cleared after one step
        if options and not self._prev_options:
            self._reset_state = 1
        elif not options:
            self._reset_state = 0
        self._prev_options = options

        # translation: [X, Y, Z]
        dpos = np.array([
             self._xy_sign * lx,    # left  (+right)
            -self._xy_sign * ly,    # forward (+up stick → +Y in robot frame)
             r2 - l2,               # vertical (R2 up, L2 down)
        ], dtype=float)

        # raw_drotation = [roll, pitch, yaw]
        # base class will reindex to [pitch, roll, yaw] and negate yaw,
        # so we set yaw = -rx so that stick-right → positive yaw after negation.
        if self._no_rotation:
            raw_drotation = np.zeros(3)
        elif self._yaw_only:
            raw_drotation = np.array([0.0, 0.0, -rx], dtype=float)
        else:
            raw_drotation = np.array([
                float(r1) - float(l1),   # roll   (R1 → roll right)
                -ry,                      # pitch  (stick up → +pitch)
                -rx,                      # yaw    (stick right → +yaw after base flip)
            ], dtype=float)

        return dict(
            dpos=dpos,
            rotation=np.eye(3),
            raw_drotation=raw_drotation,
            grasp=self._grasp,
            reset=self._reset_state,
            base_mode=0,
        )

    def _postprocess_device_outputs(self, dpos, drotation):
        dpos      = np.clip(dpos      * self.pos_sensitivity, -1.0, 1.0)
        drotation = np.clip(drotation * self.rot_sensitivity, -1.0, 1.0)
        return dpos, drotation
