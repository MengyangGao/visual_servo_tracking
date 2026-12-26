from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True, frozen=True)
class DashboardTelemetry:
    robot: str
    target: str
    servo_mode: str
    actuator_mode: str
    tracking_state: str
    manipulation_state: str
    sim_time_s: float
    position_error_m: float
    image_error_px: float
    contact_force_n: float = 0.0
    policy_phase: str | None = None


class DashboardRenderer:
    """Compose a readable 16:9 presentation frame from a camera overlay."""

    def __init__(self, width: int = 960, height: int = 540) -> None:
        self.width = int(width)
        self.height = int(height)
        if self.width < 640 or self.height < 360:
            raise ValueError("dashboard must be at least 640x360")

    def render(
        self, camera_bgr: np.ndarray, telemetry: DashboardTelemetry
    ) -> np.ndarray:
        canvas = np.full((self.height, self.width, 3), (36, 28, 18), dtype=np.uint8)
        panel_width = int(self.width * 0.30)
        view_width = self.width - panel_width
        frame = np.asarray(camera_bgr, dtype=np.uint8)
        scale = min(view_width / frame.shape[1], self.height / frame.shape[0])
        resized = cv2.resize(
            frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        y = (self.height - resized.shape[0]) // 2
        x = (view_width - resized.shape[1]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        cv2.rectangle(
            canvas, (view_width, 0), (self.width - 1, self.height - 1), (52, 39, 24), -1
        )
        factor = min(self.width / 960, self.height / 540)
        pad = round(22 * factor)
        cv2.putText(
            canvas,
            "MUJOCO VISUAL SERVO",
            (view_width + pad, round(42 * factor)),
            cv2.FONT_HERSHEY_DUPLEX,
            0.60 * factor,
            (178, 229, 76),
            1,
            cv2.LINE_AA,
        )
        rows = (
            ("ROBOT", telemetry.robot),
            ("TARGET", telemetry.target),
            ("SERVO", telemetry.servo_mode.upper()),
            ("ACTUATOR", telemetry.actuator_mode.upper()),
            ("TRACKING", telemetry.tracking_state),
            ("TASK", telemetry.policy_phase or telemetry.manipulation_state),
            ("TIME", f"{telemetry.sim_time_s:6.2f} s"),
            ("EE TO COMMAND", f"{1000.0 * telemetry.position_error_m:6.1f} mm"),
            (
                "IMAGE ERROR",
                "n/a"
                if telemetry.servo_mode.lower() == "pbvs"
                else f"{telemetry.image_error_px:.1f} px",
            ),
            ("GRIP FORCE", f"{telemetry.contact_force_n:6.2f} N"),
        )
        for index, (label, value) in enumerate(rows):
            yy = round((83 + index * 44) * factor)
            text_width = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)[0][0]
            value_scale = min(
                0.54 * factor, (panel_width - 2 * pad) / max(1, text_width)
            )
            cv2.putText(
                canvas,
                label,
                (view_width + pad, yy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40 * factor,
                (198, 185, 163),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                value,
                (view_width + pad, yy + round(20 * factor)),
                cv2.FONT_HERSHEY_SIMPLEX,
                value_scale,
                (240, 244, 250),
                1,
                cv2.LINE_AA,
            )
        return canvas
