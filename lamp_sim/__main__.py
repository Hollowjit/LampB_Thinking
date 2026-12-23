from __future__ import annotations

import argparse
import webbrowser

from lamp_follow import LampConfig, load_config

from .server import make_server


def main() -> None:
    parser = argparse.ArgumentParser(prog="python3 -m lamp_sim", description="Watch the lamp follow a hand.")
    parser.add_argument("--config", help="JSON file with settings to override")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    args = parser.parse_args()

    try:
        config = load_config(args.config) if args.config else LampConfig()
    except (OSError, ValueError) as error:
        parser.error(f"cannot use {args.config}: {error}")
    try:
        server = make_server(config, args.port)
    except OSError as error:
        parser.error(f"cannot use port {args.port}: {error}. Try another with --port")
    address = f"http://127.0.0.1:{server.server_port}/"
    print(f"Lamp simulation: {address}  (Ctrl+C to quit)")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
