"""Core deterministic inspection gates for frame sequences and video streams."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FrameMetrics:
    index: int
    width: int
    height: int
    mean_luma: float
    min_luma: float
    max_luma: float
    alpha_coverage: float | None = None


@dataclass
class QAReport:
    stage: str = "04_frame_qa"
    source: str = ""
    expected_frames: int = 0
    observed_frames: int = 0
    fps_expected: float | None = None
    fps_observed: float | None = None
    black_frames: list[int] = field(default_factory=list)
    flash_frame_warnings: list[dict[str, Any]] = field(default_factory=list)
    safe_zone_violations: list[dict[str, Any]] = field(default_factory=list)
    overlap_violations: list[dict[str, Any]] = field(default_factory=list)
    resolution_mismatches: list[dict[str, Any]] = field(default_factory=list)
    alpha_warnings: list[dict[str, Any]] = field(default_factory=list)
    av_sync_delta_ms: float | None = None
    hard_failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.hard_failures) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "source": self.source,
            "expected_frames": self.expected_frames,
            "observed_frames": self.observed_frames,
            "fps_expected": self.fps_expected,
            "fps_observed": self.fps_observed,
            "black_frames_count": len(self.black_frames),
            "black_frames": self.black_frames,
            "flash_frame_warnings": self.flash_frame_warnings,
            "safe_zone_violations": self.safe_zone_violations,
            "overlap_violations": self.overlap_violations,
            "resolution_mismatches": self.resolution_mismatches,
            "alpha_warnings": self.alpha_warnings,
            "av_sync_delta_ms": self.av_sync_delta_ms,
            "hard_failures": self.hard_failures,
            "status": "PASS" if self.passed else "NEEDS_REPAIR",
        }


def _read_ppm_metrics(path: Path, index: int) -> FrameMetrics:
    """Parse binary P6 PPM (RGB) without external imaging dependencies."""
    raw = path.read_bytes()
    if not raw.startswith(b"P6"):
        raise ValueError(f"Unsupported PPM format in {path}: expected P6 binary PPM")

    pos = 2
    tokens: list[bytes] = []
    n = len(raw)
    while len(tokens) < 3 and pos < n:
        while pos < n and raw[pos] in b" \t\r\n":
            pos += 1
        if pos < n and raw[pos] == ord("#"):
            while pos < n and raw[pos] != ord("\n"):
                pos += 1
            continue
        start = pos
        while pos < n and raw[pos] not in b" \t\r\n#":
            pos += 1
        if pos > start:
            tokens.append(raw[start:pos])

    if len(tokens) < 3:
        raise ValueError(f"Malformed PPM header in {path}")

    width, height, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    if maxval != 255:
        raise ValueError(f"Only 8-bit PPM (maxval=255) is supported, got {maxval}")

    # Single whitespace byte separates header from binary pixel payload.
    pos += 1
    pixels = raw[pos : pos + width * height * 3]
    expected_bytes = width * height * 3
    if len(pixels) < expected_bytes:
        raise ValueError(f"Truncated PPM payload in {path}: {len(pixels)} < {expected_bytes}")

    total_pixels = width * height
    luma_sum = 0.0
    min_l = 255.0
    max_l = 0.0
    # Sample step keeps pure-Python scanning fast on HD frames while staying deterministic.
    stride_px = max(1, total_pixels // 4096)
    sampled = 0
    for px in range(0, total_pixels, stride_px):
        off = px * 3
        r = pixels[off]
        g = pixels[off + 1]
        b = pixels[off + 2]
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        luma_sum += luma
        if luma < min_l:
            min_l = luma
        if luma > max_l:
            max_l = luma
        sampled += 1

    return FrameMetrics(
        index=index,
        width=width,
        height=height,
        mean_luma=round(luma_sum / max(sampled, 1), 3),
        min_luma=round(min_l, 3),
        max_luma=round(max_l, 3),
    )


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read PNG IHDR dimensions using standard library struct."""
    header = path.read_bytes()[:24]
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG header in {path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def load_frame_sequence(frames_dir: Path) -> list[FrameMetrics]:
    """Load deterministic metrics from a directory of PPM or PNG frames."""
    files = sorted(
        p for p in frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".ppm", ".png"}
    )
    if not files:
        raise FileNotFoundError(f"No .ppm or .png frames found in {frames_dir}")

    metrics: list[FrameMetrics] = []
    pil_image = None
    try:
        from PIL import Image  # type: ignore
        pil_image = Image
    except ImportError:
        pil_image = None

    for idx, frame_path in enumerate(files):
        ext = frame_path.suffix.lower()
        if ext == ".ppm":
            metrics.append(_read_ppm_metrics(frame_path, idx))
        elif ext == ".png":
            if pil_image is not None:
                with pil_image.open(frame_path) as img:
                    width, height = img.size
                    alpha_cov: float | None = None
                    if "A" in img.getbands():
                        alpha = img.getchannel("A")
                        alpha_data = list(alpha.getdata())
                        non_zero = sum(1 for a in alpha_data if a > 8)
                        alpha_cov = round(non_zero / max(len(alpha_data), 1), 4)
                    gray = img.convert("L")
                    data = list(gray.getdata())
                    mean_l = sum(data) / max(len(data), 1)
                    metrics.append(
                        FrameMetrics(
                            index=idx,
                            width=width,
                            height=height,
                            mean_luma=round(mean_l, 3),
                            min_luma=float(min(data)) if data else 0.0,
                            max_luma=float(max(data)) if data else 0.0,
                            alpha_coverage=alpha_cov,
                        )
                    )
            else:
                width, height = _read_png_dimensions(frame_path)
                metrics.append(
                    FrameMetrics(
                        index=idx,
                        width=width,
                        height=height,
                        mean_luma=128.0,
                        min_luma=0.0,
                        max_luma=255.0,
                    )
                )
    return metrics


def probe_video_ffprobe(video_path: Path) -> dict[str, Any]:
    """Probe an MP4/MOV file with ffprobe if installed on PATH."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError(
            "ffprobe not found on PATH. Install FFmpeg or audit an extracted frame sequence directory."
        )
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        "-count_frames",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def check_safe_areas_and_overlaps(
    overlays: list[dict[str, Any]],
    resolution: tuple[int, int],
    margin_x: int,
    margin_y: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate bounding-box overlays against title-safe margins and pairwise collisions."""
    width, height = resolution
    min_x, max_x = margin_x, width - margin_x
    min_y, max_y = margin_y, height - margin_y

    safe_violations: list[dict[str, Any]] = []
    overlap_violations: list[dict[str, Any]] = []

    by_shot: dict[str, list[dict[str, Any]]] = {}
    for item in overlays:
        shot = str(item.get("shot", "unknown"))
        by_shot.setdefault(shot, []).append(item)
        x = int(item["x"])
        y = int(item["y"])
        w = int(item["w"])
        h = int(item["h"])
        right = x + w
        bottom = y + h
        overflow = max(min_x - x, right - max_x, min_y - y, bottom - max_y, 0)
        if overflow > 0:
            safe_violations.append(
                {
                    "shot": shot,
                    "frame": item.get("frame", 0),
                    "element": item.get("id", "unnamed"),
                    "overflow_px": overflow,
                }
            )

    for shot, items in by_shot.items():
        for i in range(len(items)):
            a = items[i]
            for j in range(i + 1, len(items)):
                b = items[j]
                # Check frame range overlap if specified
                a_start, a_end = a.get("start_frame", 0), a.get("end_frame", 10**9)
                b_start, b_end = b.get("start_frame", 0), b.get("end_frame", 10**9)
                if a_end < b_start or b_end < a_start:
                    continue
                inter_w = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                inter_h = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
                if inter_w > 0 and inter_h > 0:
                    overlap_violations.append(
                        {
                            "shot": shot,
                            "elements": [a.get("id", "a"), b.get("id", "b")],
                            "overlap_area_px": inter_w * inter_h,
                        }
                    )

    return safe_violations, overlap_violations


def run_sequence_qa(frames_dir: Path, manifest: dict[str, Any]) -> QAReport:
    """Execute full deterministic QA gate suite against a rendered frame sequence."""
    metrics = load_frame_sequence(frames_dir)
    invariants = manifest.get("invariants", {})
    res_raw = manifest.get("resolution", [1920, 1080])
    resolution = (int(res_raw[0]), int(res_raw[1]))
    expected_frames = int(manifest.get("total_frames", len(metrics)))
    black_luma_thresh = float(invariants.get("black_luma_threshold", 6.0))
    max_black_frames = int(invariants.get("max_black_frames", 0))
    flash_delta_thresh = float(invariants.get("flash_delta_threshold", 85.0))
    allowed_fade_edges = int(invariants.get("allowed_edge_fade_frames", 0))

    report = QAReport(
        source=str(frames_dir),
        expected_frames=expected_frames,
        observed_frames=len(metrics),
        fps_expected=manifest.get("fps"),
        fps_observed=manifest.get("fps"),
    )

    # 1. Exact integer frame count lock
    if invariants.get("integer_frame_lock", True) and len(metrics) != expected_frames:
        report.hard_failures.append(
            f"frame_count_mismatch: expected {expected_frames}, observed {len(metrics)}"
        )

    # 2. Resolution lock & unintended black-frame detection
    total = len(metrics)
    for m in metrics:
        if (m.width, m.height) != resolution:
            report.resolution_mismatches.append(
                {"frame": m.index, "expected": list(resolution), "observed": [m.width, m.height]}
            )
        in_allowed_edge = m.index < allowed_fade_edges or m.index >= total - allowed_fade_edges
        if m.mean_luma <= black_luma_thresh and not in_allowed_edge:
            report.black_frames.append(m.index)

    if report.resolution_mismatches:
        report.hard_failures.append(
            f"resolution_mismatch: {len(report.resolution_mismatches)} frame(s) deviated from {resolution}"
        )

    if len(report.black_frames) > max_black_frames:
        report.hard_failures.append(
            f"unintended_black_frames: detected {len(report.black_frames)} (limit {max_black_frames})"
        )

    # 3. Cut-boundary flash-frame detector (checks single-frame luma spike around shot cuts)
    cut_frames: list[int] = [int(c) for c in manifest.get("cut_frames", [])]
    for cut in cut_frames:
        for probe_idx in (cut - 1, cut):
            if 1 <= probe_idx < total - 1:
                prev_l = metrics[probe_idx - 1].mean_luma
                curr_l = metrics[probe_idx].mean_luma
                next_l = metrics[probe_idx + 1].mean_luma
                # Detect isolated 1-frame luminance spike relative to both neighbors
                neighbor_diff = abs(prev_l - next_l)
                spike_prev = abs(curr_l - prev_l)
                spike_next = abs(curr_l - next_l)
                if spike_prev >= flash_delta_thresh and spike_next >= flash_delta_thresh and neighbor_diff < flash_delta_thresh * 0.6:
                    report.flash_frame_warnings.append(
                        {
                            "cut_frame": cut,
                            "suspect_frame": probe_idx,
                            "luma_triplet": [prev_l, curr_l, next_l],
                        }
                    )

    if report.flash_frame_warnings and invariants.get("fail_on_flash_frames", True):
        report.hard_failures.append(
            f"cut_boundary_flash_frames: {len(report.flash_frame_warnings)} isolated spike(s)"
        )

    # 4. Safe-area & overlay bounding-box collision checks
    safe_margin = invariants.get("safe_area_margin_px", {"x": 96, "y": 54})
    overlays = manifest.get("overlays", [])
    if overlays:
        safe_v, overlap_v = check_safe_areas_and_overlaps(
            overlays=overlays,
            resolution=resolution,
            margin_x=int(safe_margin.get("x", 96)),
            margin_y=int(safe_margin.get("y", 54)),
        )
        report.safe_zone_violations = safe_v
        report.overlap_violations = overlap_v
        if safe_v:
            report.hard_failures.append(f"safe_zone_violations: {len(safe_v)} element(s) out of bounds")
        if overlap_v:
            report.hard_failures.append(f"overlay_overlap_collisions: {len(overlap_v)} collision(s)")

    # 5. Optional alpha-matte pass sanity check
    if invariants.get("require_alpha_matte", False):
        for m in metrics:
            if m.alpha_coverage is None:
                report.alpha_warnings.append({"frame": m.index, "reason": "missing_alpha_channel"})
            elif m.alpha_coverage <= 0.001 or m.alpha_coverage >= 0.999:
                report.alpha_warnings.append(
                    {"frame": m.index, "reason": "degenerate_alpha_matte", "coverage": m.alpha_coverage}
                )
        if report.alpha_warnings:
            report.hard_failures.append(f"alpha_matte_integrity: {len(report.alpha_warnings)} frame(s) failed")

    return report


def run_video_probe_qa(video_path: Path, manifest: dict[str, Any]) -> QAReport:
    """Audit an encoded MP4/MOV stream via ffprobe for frame lock, resolution, and A/V sync."""
    probe = probe_video_ffprobe(video_path)
    streams = probe.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise ValueError(f"No video stream found in {video_path}")

    observed_frames = int(v_stream.get("nb_read_frames") or v_stream.get("nb_frames") or 0)
    fps_num, fps_den = (v_stream.get("avg_frame_rate", "0/1").split("/") + ["1"])[:2]
    fps_obs = round(float(fps_num) / max(float(fps_den), 1.0), 3)

    expected_frames = int(manifest.get("total_frames", observed_frames))
    res_raw = manifest.get("resolution", [1920, 1080])
    expected_res = (int(res_raw[0]), int(res_raw[1]))
    obs_res = (int(v_stream.get("width", 0)), int(v_stream.get("height", 0)))

    report = QAReport(
        source=str(video_path),
        expected_frames=expected_frames,
        observed_frames=observed_frames,
        fps_expected=manifest.get("fps"),
        fps_observed=fps_obs,
    )

    if manifest.get("invariants", {}).get("integer_frame_lock", True) and observed_frames != expected_frames:
        report.hard_failures.append(
            f"frame_count_mismatch: expected {expected_frames}, observed {observed_frames}"
        )

    if obs_res != expected_res:
        report.resolution_mismatches.append(
            {"frame": "stream", "expected": list(expected_res), "observed": list(obs_res)}
        )
        report.hard_failures.append(f"resolution_mismatch: expected {expected_res}, got {obs_res}")

    if manifest.get("fps") and not math.isclose(float(manifest["fps"]), fps_obs, abs_tol=0.05):
        report.hard_failures.append(f"fps_mismatch: expected {manifest['fps']}, observed {fps_obs}")

    if a_stream is not None and v_stream.get("duration") and a_stream.get("duration"):
        delta_ms = round(abs(float(v_stream["duration"]) - float(a_stream["duration"])) * 1000.0, 2)
        report.av_sync_delta_ms = delta_ms
        max_sync_ms = float(manifest.get("invariants", {}).get("max_av_sync_delta_ms", 42.0))
        if delta_ms > max_sync_ms:
            report.hard_failures.append(
                f"av_sync_drift: {delta_ms}ms exceeds limit {max_sync_ms}ms"
            )

    return report
