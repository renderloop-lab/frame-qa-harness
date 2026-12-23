"""Command-line entrypoint for frame-qa-harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .checks import run_sequence_qa, run_video_probe_qa


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frame-qa",
        description="Deterministic frame-level QA gate for rendered image sequences and video files.",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to declarative scene/render contract JSON file.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--frames-dir",
        type=Path,
        help="Directory of rendered .ppm or .png frame files.",
    )
    group.add_argument(
        "--video",
        type=Path,
        help="Path to rendered .mp4/.mov file (requires ffprobe on PATH).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to write qa.report.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.frames_dir is not None:
        report = run_sequence_qa(args.frames_dir, manifest)
    else:
        report = run_video_probe_qa(args.video, manifest)

    payload = json.dumps(report.to_dict(), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
