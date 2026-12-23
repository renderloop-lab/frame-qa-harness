"""Automated test suite for frame-qa-harness (pure Python, zero external deps)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from frame_qa_harness.checks import run_sequence_qa
from frame_qa_harness.cli import main


def _write_solid_ppm(path: Path, width: int, height: int, rgb: tuple[int, int, int]) -> None:
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    payload = bytes(rgb) * (width * height)
    path.write_bytes(header + payload)


class FrameQAHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base_manifest = {
            "fps": 24,
            "resolution": [64, 36],
            "total_frames": 8,
            "cut_frames": [4],
            "invariants": {
                "integer_frame_lock": True,
                "safe_area_margin_px": {"x": 6, "y": 4},
                "max_black_frames": 0,
                "black_luma_threshold": 6.0,
                "flash_delta_threshold": 85.0,
                "fail_on_flash_frames": True,
            },
            "overlays": [
                {
                    "id": "title_card",
                    "shot": "shot_01",
                    "frame": 1,
                    "start_frame": 0,
                    "end_frame": 3,
                    "x": 10,
                    "y": 8,
                    "w": 40,
                    "h": 12,
                }
            ],
        }

    def test_clean_sequence_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            frames_dir.mkdir()
            for i in range(8):
                color = (90, 110, 130) if i < 4 else (140, 130, 120)
                _write_solid_ppm(frames_dir / f"frame_{i:04d}.ppm", 64, 36, color)

            report = run_sequence_qa(frames_dir, self.base_manifest)
            self.assertTrue(report.passed, report.to_dict())
            self.assertEqual(report.observed_frames, 8)
            self.assertEqual(report.black_frames, [])
            self.assertEqual(report.flash_frame_warnings, [])

    def test_detects_unintended_black_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            frames_dir.mkdir()
            for i in range(8):
                color = (0, 0, 0) if i == 3 else (100, 100, 100)
                _write_solid_ppm(frames_dir / f"frame_{i:04d}.ppm", 64, 36, color)

            report = run_sequence_qa(frames_dir, self.base_manifest)
            self.assertFalse(report.passed)
            self.assertEqual(report.black_frames, [3])

    def test_detects_cut_boundary_flash_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            frames_dir.mkdir()
            for i in range(8):
                if i == 4:
                    color = (250, 250, 250)  # Single-frame flash at cut boundary
                else:
                    color = (60, 65, 70)
                _write_solid_ppm(frames_dir / f"frame_{i:04d}.ppm", 64, 36, color)

            report = run_sequence_qa(frames_dir, self.base_manifest)
            self.assertFalse(report.passed)
            self.assertEqual(len(report.flash_frame_warnings), 1)
            self.assertEqual(report.flash_frame_warnings[0]["suspect_frame"], 4)

    def test_detects_safe_area_overflow_and_overlap(self) -> None:
        manifest = json.loads(json.dumps(self.base_manifest))
        manifest["overlays"].append(
            {
                "id": "lower_third_overflow",
                "shot": "shot_01",
                "frame": 2,
                "start_frame": 0,
                "end_frame": 3,
                "x": 30,
                "y": 14,
                "w": 36,  # Extends to x=66 > 64-6
                "h": 14,
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            frames_dir.mkdir()
            for i in range(8):
                _write_solid_ppm(frames_dir / f"frame_{i:04d}.ppm", 64, 36, (100, 100, 100))

            report = run_sequence_qa(frames_dir, manifest)
            self.assertFalse(report.passed)
            self.assertEqual(len(report.safe_zone_violations), 1)
            self.assertEqual(len(report.overlap_violations), 1)

    def test_cli_outputs_json_and_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            frames_dir = tmp_path / "frames"
            frames_dir.mkdir()
            for i in range(8):
                _write_solid_ppm(frames_dir / f"frame_{i:04d}.ppm", 64, 36, (110, 110, 110))
            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(json.dumps(self.base_manifest), encoding="utf-8")
            out_path = tmp_path / "qa.report.json"

            code = main(
                [
                    "--manifest",
                    str(manifest_path),
                    "--frames-dir",
                    str(frames_dir),
                    "--output",
                    str(out_path),
                ]
            )
            self.assertEqual(code, 0)
            parsed = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
