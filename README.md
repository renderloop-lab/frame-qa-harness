# frame-qa-harness

Deterministic frame-level render QA harness for procedural 3D, motion-graphics, and automated visual pipelines.

Part of [RenderLoop Lab](https://renderloop-lab.github.io/).

## What It Checks

`frame-qa-harness` evaluates headless render outputs against a declarative JSON contract and returns a machine-readable `qa.report.json` with strict pass/fail exit codes (`0` pass, `1` needs repair) suitable for autonomous coding and repair loops:

- **Integer-frame duration lock** — exact frame count parity against the shot manifest.
- **Unintended black-frame gate** — flags luminance drop-outs outside declared edge fades.
- **Cut-boundary flash-frame detector** — catches isolated 1-frame luminance spikes across shot cuts.
- **Title-safe & overlay collision checks** — enforces safe-area margins and flags overlapping HUD/typography bounds.
- **Resolution & A/V sync stream auditing** — validates stream dimensions, frame rate, and A/V duration drift via `ffprobe` when auditing encoded MP4/MOV renders.

## Quick Start

Zero external Python dependencies are required for binary PPM sequences and manifest checks (`Pillow` optionally enables PNG pixel/alpha inspection; `ffprobe` enables MP4/MOV stream auditing).

```bash
# Run built-in test suite
python -m unittest discover -s tests -v

# Audit a rendered frame sequence directory
python -m frame_qa_harness.cli \
  --manifest examples/sample_manifest.json \
  --frames-dir ./rendered_frames \
  --output qa.report.json

# Audit an encoded MP4/MOV stream (requires ffprobe on PATH)
python -m frame_qa_harness.cli \
  --manifest examples/sample_manifest.json \
  --video ./render_pass.mp4
```

## Example Trace Output

```json
{
  "stage": "04_frame_qa",
  "expected_frames": 8,
  "observed_frames": 8,
  "black_frames_count": 0,
  "flash_frame_warnings": [],
  "safe_zone_violations": [],
  "overlap_violations": [],
  "hard_failures": [],
  "status": "PASS"
}
```

## License

MIT
