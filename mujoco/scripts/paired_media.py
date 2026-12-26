"""Render the measured PBVS study with OpenCV and FFmpeg (no model downloads)."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

# OpenCV uses BGR.
BG = (36, 28, 18)
PANEL = (52, 39, 24)
INK = (242, 245, 239)
MUTED = (198, 185, 163)
GRID = (89, 73, 53)
GREEN = (178, 229, 76)
AMBER = (89, 176, 255)
BLUE = (255, 179, 121)
COLORS = {"sampled-oracle": BLUE, "color": GREEN, "color-fixed-gain": AMBER}


def label(img, text, x, y, size=0.52, color=INK, weight=1):
    cv2.putText(
        img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA
    )


def chart(report: dict, path: Path):
    cases = report["cases"]
    canvas = np.full((158 + 42 * len(cases), 1180, 3), BG, np.uint8)
    label(canvas, "Standoff error   /   RMS in mm", 30, 42, 0.86, INK, 2)
    label(
        canvas,
        "Panda   +   PBVS        |        120 Hz control        /        12 Hz samples        /        1.5 s warm-up",
        31,
        77,
        0.55,
        MUTED,
    )
    maximum = max(case[key]["rms_mm"] for case in cases for key in COLORS)
    for column, (key, title) in enumerate(
        zip(COLORS, ["Sampled truth", "RGB-D", "RGB-D  /  fixed gain"], strict=True)
    ):
        x = 330 + column * 280
        label(canvas, title, x, 124, 0.58, COLORS[key], 2)
    label(canvas, "Path", 31, 124, 0.54, MUTED)
    label(canvas, "Condition", 176, 124, 0.54, MUTED)
    for i, case in enumerate(cases):
        y = 161 + i * 42
        if not i or cases[i - 1]["trajectory"] != case["trajectory"]:
            cv2.line(canvas, (30, y - 25), (1150, y - 25), GRID)
            label(canvas, case["trajectory"].title(), 31, y, 0.55)
        label(canvas, case["condition"].title(), 176, y, 0.55, MUTED)
        for j, (key, color) in enumerate(COLORS.items()):
            x = 330 + j * 280
            value = case[key]["rms_mm"]
            cv2.rectangle(canvas, (x, y - 11), (x + 170, y - 2), PANEL, -1)
            cv2.rectangle(
                canvas,
                (x, y - 11),
                (x + round(170 * value / maximum), y - 2),
                color,
                -1,
            )
            label(canvas, f"{value:.2f}", x + 186, y, 0.54)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"failed to save {path}")


def frame(case: dict, protocol: dict, frames: Path, index: int) -> np.ndarray:
    canvas = np.full((460, 960, 3), BG, np.uint8)
    step = case["capture_steps"][index]
    times = np.array(case["time_s"])
    t = times[step]
    state = next(s for ts, s in reversed(case["color"]["states"]) if ts <= t)
    blocked = index in case["dropped"]
    label(canvas, "PANDA   /   RGB-D tracking", 24, 39, 0.78, INK, 2)
    label(canvas, "FIGURE EIGHT    +    PBVS", 492, 38, 0.52, MUTED)
    label(canvas, f"{t:4.2f} s", 838, 39, 0.69, INK, 2)
    if blocked:
        canvas[70:390, 24:448] = PANEL
        label(canvas, "NO CAMERA FRAME", 111, 221, 0.84, AMBER, 2)
        label(canvas, "Scheduled stream outage", 122, 256, 0.54, MUTED)
    else:
        image = cv2.imread(str(frames / f"{index:03}.png"))
        if image is None:
            raise FileNotFoundError(f"missing captured frame {index}")
        canvas[70:390, 24:448] = image
    label(canvas, "12 Hz   /   RGB-D", 24, 428, 0.52, MUTED)
    label(canvas, state, 237, 428, 0.60, GREEN if state == "TRACKING" else AMBER, 2)
    label(canvas, "Standoff error", 492, 91, 0.58, MUTED)
    label(canvas, f"{case['color']['error_mm'][step]:5.1f} mm", 745, 95, 0.95, GREEN, 2)
    label(canvas, "Sim time  /  s", 490, 428, 0.52, MUTED)
    label(canvas, "Sampled truth", 670, 428, 0.51, BLUE)
    label(canvas, "RGB-D", 861, 428, 0.51, GREEN)
    left, right, top, bottom = 534, 927, 147, 354
    duration = protocol["steps"] / protocol["control_hz"]

    def x(seconds):
        return np.rint(left + (right - left) * seconds / duration).astype(int)

    def y(mm):
        return np.rint(bottom - (bottom - top) * np.log1p(mm) / np.log1p(200)).astype(
            int
        )

    start, end = protocol["conditions"]["outage"]["outage_s"]
    cv2.rectangle(canvas, (left, top), (x(protocol["warmup_s"]), bottom), PANEL, -1)
    cv2.rectangle(canvas, (x(start), top), (x(end), bottom), (43, 56, 88), -1)
    label(canvas, "settling", left, 135, 0.44, MUTED)
    label(canvas, "outage", x(start), 135, 0.44, AMBER)
    for tick in [0, 2, 10, 50, 200]:
        cv2.line(canvas, (left, y(tick)), (right, y(tick)), GRID, 1)
        label(canvas, str(tick), 488, y(tick) + 5, 0.47, MUTED)
    for tick in range(int(duration) + 1):
        label(canvas, str(tick), x(tick) - 5, 380, 0.48, MUTED)
    cv2.line(canvas, (x(t), top), (x(t), bottom), MUTED)
    for key in ("sampled-oracle", "color"):
        errors = np.array(case[key]["error_mm"])
        points = np.column_stack((x(times[: step + 1]), y(errors[: step + 1]))).astype(
            np.int32
        )
        cv2.polylines(canvas, [points], False, COLORS[key], 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(points[-1]), 4, COLORS[key], -1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    chart(report, args.out / "paired.png")
    case = next(
        row
        for row in report["cases"]
        if row["trajectory"] == "figure-eight" and row["condition"] == "outage"
    )
    protocol = report["protocol"]
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "1",
        "-filter_complex_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "960x460",
        "-r",
        str(protocol["camera_hz"]),
        "-i",
        "pipe:0",
        "-filter_complex",
        "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4",
        "-loop",
        "0",
        str(args.out / "recovery.gif"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i in range(len(case["capture_steps"])):
            encoder.stdin.write(frame(case, protocol, args.frames, i).tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


if __name__ == "__main__":
    main()
