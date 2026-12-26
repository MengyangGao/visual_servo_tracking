from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mujoco_servo.app import TrackingState, VisualServoSimulation
from mujoco_servo.benchmark import build_parser, run_matrix
from mujoco_servo.config import DemoConfig
from mujoco_servo.paired import (
    CONDITIONS,
    DETECTORS,
    STEPS,
    TRAJECTORIES,
    _score,
    _Trial,
)
from mujoco_servo.perception import ColorSegmentationPerception, Detection


def test_velocity_filter_obeys_elapsed_time_and_reference_rate():
    gain = VisualServoSimulation._velocity_gain
    assert gain(1 / 24) == pytest.approx(0.35)
    assert gain(0) == 0
    # With a constant measurement, a single long update must equal two updates.
    assert 1 - gain(0.1) == pytest.approx((1 - gain(0.03)) * (1 - gain(0.07)))


def test_sampled_truth_uses_camera_clock_and_confirms_reacquisition():
    condition = CONDITIONS["outage"]
    config = condition.config("sampled-oracle", "figure-eight", 7)
    with _Trial(config, condition) as trial:
        summary = trial.run()
        report = _score(trial, summary)
    assert len(trial.captures) == 72
    assert summary.dropped_camera_frames == 9
    assert summary.perception_updates == 63
    assert summary.lost_events == summary.reacquire_events == 1
    assert summary.hold_steps > 0
    assert summary.oracle_truth_steps + summary.hold_steps == STEPS
    assert report["relock_ms"] > 150
    assert report["resettle_ms"] >= report["relock_ms"]
    assert [s for _, s in report["states"]] == [
        "TRACKING",
        "LOST",
        "REACQUIRING",
        "TRACKING",
    ]
    assert summary.mean_camera_render_ms == 0.0


def test_late_frames_cannot_rewind_pose_or_confirm_reacquisition():
    app = VisualServoSimulation(
        DemoConfig(detector="color", viewer=False, headless=True)
    )

    def deliver(capture_time: float, x: float):
        detection = Detection(True, "color", np.array([x, 0.1, 0.4]), score=1.0)
        # Stagger capture and delivery times to simulate packet reordering.
        app._mark_detection_available(detection, capture_time, 1.0, 0.5, 1.1)
        return app._consume_visual_detection(detection, 0.5)

    assert deliver(0.2, 0.51) == (1, 0)
    assert deliver(0.4, 0.53) == (1, 0)
    assert deliver(0.3, 0.50) == (0, 1)
    assert app._last_observed_time_s == 0.4
    assert app._estimated_target_velocity[0] > 0
    app._enter_lost(0.42)
    np.testing.assert_array_equal(app._estimated_target_velocity, np.zeros(3))
    assert deliver(0.45, 0.52) == (1, 0)
    assert deliver(0.44, 0.49) == (0, 1)
    assert deliver(0.46, 0.53) == (1, 0)
    assert app.tracking_state == TrackingState.REACQUIRING
    assert deliver(0.47, 0.54) == (1, 0)
    assert app.tracking_state == TrackingState.TRACKING
    assert app._last_observed_target[0] == 0.54


def test_visual_worker_does_not_receive_simulator_target(monkeypatch):
    app = VisualServoSimulation(
        DemoConfig(detector="color", headless=True, viewer=False)
    )

    def check(observation, truth_position, target, prompt):
        assert truth_position is None
        return Detection(False, "color", None)

    monkeypatch.setattr(app.perception, "detect", check)
    app._detect_in_worker(None, np.array([0.5, 0.1, 0.4]), app.target, "cup")
    assert not app._task_succeeded(app.get_state(), 0.0)


def test_color_tracking_history_resets_between_episodes():
    detector = ColorSegmentationPerception()
    detector._confidence = 0.9
    detector._lost_frames = 3
    detector._last_bbox = np.ones(4)
    detector.reset()
    assert detector._last_bbox is None
    assert detector._confidence == 0
    assert detector._lost_frames == 0


def test_benchmark_cannot_pass_a_grasp_on_distance_alone():
    args = build_parser().parse_args(
        [
            "--robots",
            "panda",
            "--actuator-modes",
            "position",
            "--trajectories",
            "static",
            "--steps",
            "1",
            "--task",
            "grasp",
            "--static-position-mm",
            "1000",
        ]
    )
    result = run_matrix(args)["scenarios"][0]
    assert not result["task_succeeded"]
    assert not result["acceptance"]["passed"]


def test_repository_report_is_consistent_with_control_traces():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "media" / "paired.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(data["cases"]) == len(TRAJECTORIES) * len(CONDITIONS)
    assert {(r["trajectory"], r["condition"]) for r in data["cases"]} == {
        (p, c) for p in TRAJECTORIES for c in CONDITIONS
    }
    for case in data["cases"]:
        assert len(case["time_s"]) == STEPS
        assert len(case["capture_steps"]) == 72
        assert (
            case["color"]["truth_steps"] == case["color-fixed-gain"]["truth_steps"] == 0
        )
        assert case["sampled-oracle"]["truth_steps"] > 0
        for detector in DETECTORS:
            trial = case[detector]
            err = np.array(trial["error_mm"])[
                np.array(case["time_s"]) >= data["protocol"]["warmup_s"]
            ]
            assert trial["rms_mm"] == pytest.approx(
                np.sqrt(np.mean(err**2)), abs=0.00011
            )
            assert trial["peak_mm"] == pytest.approx(err.max(), abs=0.00011)
            assert trial["p95_mm"] == pytest.approx(np.percentile(err, 95), abs=0.00011)


def test_controller_allows_fresh_global_search_only_after_track_loss():
    app = VisualServoSimulation(
        DemoConfig(detector="color", headless=True, viewer=False)
    )
    tracker = app.perception
    assert isinstance(tracker, ColorSegmentationPerception)
    app._tracking_state = TrackingState.TRACKING
    tracker._last_bbox = np.array([20, 20, 40, 40])
    app._prepare_color_search()
    assert tracker._last_bbox is not None
    app._enter_lost(0.75)
    app._prepare_color_search()
    assert tracker._last_bbox is None
