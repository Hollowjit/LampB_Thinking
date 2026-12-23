"""Run hand tracking: python -m lamp_vision"""

import argparse
import sys
import time

from .camera import CameraError, parse_source, read_frames
from .hand_tracker import HandReading, HandTracker
from .model import ModelError, ensure_model


def describe(reading: HandReading) -> str:
    if not reading.visible:
        return "no hand visible"
    return f"hand x={reading.x:.3f} y={reading.y:.3f}"


def run(frames, tracker, on_reading) -> None:
    """Track every frame. Stops when on_reading returns False or frames run out."""
    fps = 0.0
    previous = time.perf_counter()
    for frame, captured_at in frames:
        reading = tracker.track(frame, captured_at)
        now = time.perf_counter()
        current = 1 / max(now - previous, 1e-6)
        fps = current if fps == 0 else 0.9 * fps + 0.1 * current
        previous = now
        if on_reading(frame, reading, fps) is False:
            return


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lamp_vision", description=__doc__)
    parser.add_argument(
        "--source", type=parse_source, default=0,
        help="webcam number, video file or stream URL (default: 0)",
    )
    parser.add_argument(
        "--no-preview", action="store_true",
        help="print one line per frame instead of opening a window",
    )
    args = parser.parse_args(argv)

    if args.no_preview:
        def on_reading(frame, reading, fps):
            print(f"{describe(reading)}  ({fps:.0f} fps)", flush=True)
    else:
        from . import preview

        def on_reading(frame, reading, fps):
            return preview.show(preview.draw(frame, reading, fps))

    try:
        with HandTracker(ensure_model()) as tracker:
            run(read_frames(args.source), tracker, on_reading)
    except (CameraError, ModelError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if not args.no_preview:
            preview.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
