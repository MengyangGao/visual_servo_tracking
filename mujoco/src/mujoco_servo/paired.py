"""Compare a sampled privileged sensor and RGB-D in matched PBVS episodes."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .app import RunSummary, TrackingState, VisualServoSimulation
from .config import CameraConfig, ControllerConfig, DemoConfig

TRAJECTORIES = ("circle", "figure-eight", "waypoints")
CONTROL_HZ = 120
CAMERA_HZ = 12
STEPS = 720
WARMUP_S = 1.5
TIMEOUT_S = 0.25
DETECTORS = ("sampled-oracle", "color", "color-fixed-gain")


@dataclass(frozen=True)
class Condition:
    latency_s: float = 0.0
    rgb_noise_std: float = 0.0
    depth_noise_std_m: float = 0.0
    outage_s: tuple[float, float] | None = None

    def config(self, detector: str, trajectory: str, seed: int) -> DemoConfig:
        return DemoConfig(
            robot="panda",
            target="cup",
            detector=detector,
            trajectory=trajectory,
            steps=STEPS,
            headless=True,
            viewer=False,
            realtime=False,
            manual_control=False,
            camera_fps=CAMERA_HZ,
            seed=seed,
            perception_latency_s=self.latency_s,
            detection_timeout_s=TIMEOUT_S,
            reacquire_confirm_frames=3,
            camera=CameraConfig(
                width=424,
                height=320,
                rgb_noise_std=self.rgb_noise_std,
                depth_noise_std=self.depth_noise_std_m,
            ),
            controller=ControllerConfig(servo_mode="pbvs", control_hz=CONTROL_HZ),
        )


CONDITIONS = {
    "clean": Condition(),
    "delayed": Condition(latency_s=0.08),
    "noisy": Condition(rgb_noise_std=6.0, depth_noise_std_m=0.002),
    "outage": Condition(outage_s=(3.0, 3.75)),
}


class _Trial(VisualServoSimulation):
    """The disturbance acts at capture time. Truth is logged after the controller step."""

    def __init__(
        self, config: DemoConfig, condition: Condition, frames: Path | None = None
    ):
        super().__init__(config)
        self.outage = condition.outage_s
        self.frames = frames
        self.captures: list[tuple[float, bool]] = []
        self.targets: list[tuple[float, ...]] = []
        self.errors_mm: list[float] = []
        self.states: list[str] = []
        if frames is not None:
            frames.mkdir(parents=True, exist_ok=True)

    def _drop_perception_frame(self) -> bool:
        t = float(self.scene.data.time)
        dropped = (
            self.outage is not None and self.outage[0] <= t + 1e-10 < self.outage[1]
        )
        self.captures.append((t, dropped))
        self._dropped_camera_frames += int(dropped)
        return dropped

    def _execute_control_step(self, viewer, tick, step_index):
        n = len(self.captures)
        outcome = super()._execute_control_step(viewer, tick, step_index)
        t = outcome.servo_state.time_s
        self.targets.append((t, *outcome.truth_target_position))
        self.errors_mm.append(outcome.error_m * 1000.0)
        self.states.append(self.tracking_state.value)
        if (
            self.frames is not None
            and len(self.captures) > n
            and not self.captures[-1][1]
        ):
            # Draw only the current observation. No stale images during a blackout.
            obs = self._last_camera_observation
            if obs is None or abs(obs.sim_time_s - t) > 1e-8:
                raise RuntimeError("preview needs a fresh RGB-D observation")
            image = obs.frame_bgr.copy()
            detection = self._last_detection
            if (
                detection is not None
                and detection.success
                and detection.bbox_xyxy is not None
            ):
                x0, y0, x1, y1 = map(int, detection.bbox_xyxy)
                cv2.rectangle(image, (x0, y0), (x1, y1), (151, 233, 33), 2)
            if not cv2.imwrite(str(self.frames / f"{n:03}.png"), image):
                raise OSError("cannot save RGB-D preview")
        return outcome


class _FixedGainTrial(_Trial):
    """One-variable ablation with the original per-frame velocity gain."""

    @staticmethod
    def _velocity_gain(dt_s: float) -> float:
        return 0.35


def _score(trial: _Trial, result: RunSummary) -> dict:
    times = np.asarray(trial.targets)[:, 0]
    errors = np.asarray(trial.errors_mm)
    if not np.isfinite(errors).all() or len(errors) != STEPS:
        raise ValueError("incomplete or non-finite trial")
    valid = times >= WARMUP_S - 1e-10
    evaluation = errors[valid]  # Holds and track losses stay in the denominator.
    tracking = np.asarray(trial.states) == TrackingState.TRACKING.value
    reacquired_ms = None
    settled_ms = None
    if trial.outage:
        end = trial.outage[1]
        candidates = np.flatnonzero((times >= end - 1e-10) & tracking)
        if len(candidates):
            reacquired_ms = round((times[candidates[0]] - end) * 1000, 2)
        # First full 250 ms interval with valid lock and error below 10 mm.
        for i in candidates:
            if (
                i + 30 <= len(errors)
                and tracking[i : i + 30].all()
                and (errors[i : i + 30] < 10).all()
            ):
                settled_ms = round((times[i] - end) * 1000, 2)
                break
    return {
        "rms_mm": round(float(np.sqrt(np.mean(evaluation**2))), 4),
        "p95_mm": round(float(np.percentile(evaluation, 95)), 4),
        "peak_mm": round(float(evaluation.max()), 4),
        "in_band_fraction": round(
            float(np.mean(tracking[valid] & (evaluation < 10))), 5
        ),
        "dropped_frames": result.dropped_camera_frames,
        "updates": result.perception_updates,
        "rejected": result.rejected_detections,
        "lost_events": result.lost_events,
        "reacquisitions": result.reacquire_events,
        "hold_steps": result.hold_steps,
        "truth_steps": result.oracle_truth_steps,
        "relock_ms": reacquired_ms,
        "resettle_ms": settled_ms,
        "states": [
            [round(float(t), 4), s]
            for i, (t, s) in enumerate(zip(times, trial.states, strict=True))
            if i == 0 or trial.states[i - 1] != s
        ],
        "error_mm": [round(x, 4) for x in trial.errors_mm],
    }


def run_pair(
    trajectory: str, condition_name: str, seed: int, frames: Path | None = None
) -> dict:
    condition = CONDITIONS[condition_name]
    reports = {}
    for detector in DETECTORS:
        capture = frames if detector == "color" else None
        fixed = detector == "color-fixed-gain"
        runner = _FixedGainTrial if fixed else _Trial
        with runner(
            condition.config("color" if fixed else detector, trajectory, seed),
            condition,
            capture,
        ) as trial:
            summary = trial.run()
            if detector == "sampled-oracle":
                expected = trial.targets
                schedule = trial.captures
            else:
                if trial.targets != expected or trial.captures != schedule:
                    raise RuntimeError("paired target paths or sample times diverged")
                if summary.oracle_truth_steps or summary.truth_fallback_steps:
                    raise RuntimeError("privileged input in visual trial")
            reports[detector] = _score(trial, summary)
    sample_times = {t for t, _ in schedule}
    capture_steps = [i for i, row in enumerate(expected) if row[0] in sample_times]
    if len(capture_steps) != len(schedule):
        raise RuntimeError("capture time does not match control trace")
    return {
        "trajectory": trajectory,
        "condition": condition_name,
        "capture_steps": capture_steps,
        "dropped": [i for i, (_, dropped) in enumerate(schedule) if dropped],
        "time_s": [round(float(row[0]), 4) for row in expected],
        **reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectories", nargs="+", choices=TRAJECTORIES, default=TRAJECTORIES
    )
    parser.add_argument(
        "--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS)
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--frames",
        type=Path,
        help="Save figure-eight outage frames for the README renderer.",
    )
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("seed must be non-negative")
    if args.frames and (
        "figure-eight" not in args.trajectories or "outage" not in args.conditions
    ):
        parser.error("--frames needs figure-eight and outage")
    cases = []
    for trajectory in args.trajectories:
        for condition in args.conditions:
            images = (
                args.frames
                if (trajectory, condition) == ("figure-eight", "outage")
                else None
            )
            row = run_pair(trajectory, condition, args.seed, images)
            cases.append(row)
            print(
                trajectory,
                condition,
                *(f"{d} {row[d]['rms_mm']:.2f} mm" for d in DETECTORS),
                flush=True,
            )
    report = {
        "schema_version": 1,
        "environment": {
            "mujoco": mujoco.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.system() + " " + platform.machine(),
        },
        "protocol": {
            "robot": "panda",
            "target": "cup",
            "servo_mode": "pbvs",
            "standoff_m": 0.1,
            "camera_resolution": [424, 320],
            "confirmations": 3,
            "velocity_gain": "1 - 0.65^(24 * dt_s)",
            "fixed_gain": 0.35,
            "steps": STEPS,
            "control_hz": CONTROL_HZ,
            "camera_hz": CAMERA_HZ,
            "warmup_s": WARMUP_S,
            "seed": args.seed,
            "timeout_s": TIMEOUT_S,
            "conditions": {key: asdict(CONDITIONS[key]) for key in args.conditions},
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
