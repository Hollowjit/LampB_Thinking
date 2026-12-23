from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

from lamp_follow import LampConfig, load_config

from .server import make_server
from .webcam import WebcamHand


def main() -> int:
    parser = argparse.ArgumentParser(prog="python3 -m lamp_sim", description="Watch the lamp follow a hand.")
    parser.add_argument("--config", help="JSON file with settings to override")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    parser.add_argument(
        "--webcam", nargs="?", const="0", metavar="SOURCE",
        help="follow your real hand. SOURCE is a webcam number, video file or stream URL (default: 0)",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config) if args.config else LampConfig()
    except (OSError, ValueError) as error:
        parser.error(f"cannot use {args.config}: {error}")
    webcam = WebcamHand() if args.webcam is not None else None
    try:
        server = make_server(config, args.port, webcam)
    except OSError as error:
        parser.error(f"cannot use port {args.port}: {error}. Try another with --port")
    address = f"http://127.0.0.1:{server.server_port}/"

    def announce() -> None:
        print(f"Lamp simulation: {address}  (Ctrl+C to quit)", flush=True)
        if not args.no_browser:
            webbrowser.open(address)

    try:
        if webcam:
            return follow_webcam(args.webcam, webcam, server, announce)
        announce()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def follow_webcam(source: str, webcam: WebcamHand, server, announce) -> int:
    """Track the hand until the camera stops, while the server answers in the background."""
    try:
        from lamp_vision.__main__ import run
        from lamp_vision.camera import CameraError, parse_source, read_frames
        from lamp_vision.hand_tracker import HandTracker
        from lamp_vision.model import ModelError, ensure_model

        import cv2, mediapipe  # noqa: E401, F401  Checked here for a clear message.
    except ImportError as error:
        print(f"--webcam needs hand tracking installed ({error}).\n"
              "Run: pip install -r requirements.txt", file=sys.stderr)
        return 1

    started = False

    def on_reading(frame, reading, fps) -> None:
        nonlocal started
        webcam.update(frame, reading, fps)
        if not started:  # The page opens only once the camera is known to work.
            started = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            announce()

    try:
        # The camera stays on the main thread, because macOS asks for permission only there.
        with HandTracker(ensure_model()) as tracker:
            run(read_frames(parse_source(source)), tracker, on_reading)
    except (CameraError, ModelError) as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        if started:
            server.shutdown()
    print("The video ended.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
