"""Serves the simulation page and steps one World per open page. Local use only."""

from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lamp_follow import LampConfig

from .webcam import WebcamHand
from .world import HEAD_LENGTH, Realism, World

PAGE = Path(__file__).with_name("index.html")
MAX_WORLDS = 8
MAX_BODY = 4096
REACH = 5.0  # Metres. Hands further away than this are refused.
# A webcam brings its own noise and missed frames, so none are added.
# GUESS: the latency is what sending the lamp's picture to a laptop might add.
WEBCAM_REALISM = Realism(latency=0.1, noise=0.0, miss_rate=0.0)


class Simulation:
    def __init__(self, config: LampConfig, webcam: WebcamHand | None = None) -> None:
        self._config = config
        self._webcam = webcam
        self._worlds: OrderedDict[str, World] = OrderedDict()
        self._lock = threading.Lock()

    def step(self, request: dict) -> dict:
        """Apply the page's input, move time on by request["dt"] and describe the result."""
        dt = _number(request.get("dt", 0), 0, 0.25)
        frame_rate = _number(request.get("frame_rate", Realism.frame_rate), 1, 30)
        hand = request.get("hand")
        if hand is not None:
            if not isinstance(hand, list) or len(hand) != 3:
                raise ValueError("hand must be [x, y, z] or null")
            hand = tuple(_number(v, -REACH, REACH) for v in hand)
        sighting = self._webcam.latest() if self._webcam else None
        if sighting:
            hand = sighting.hand
            frame_rate = min(30.0, max(1.0, sighting.fps))
        command = request.get("command")
        if command not in (None, "unfold", "fold", "stop", "resume"):
            raise ValueError("unknown command")

        with self._lock:
            world = self._world(str(request.get("page", "")))
            world.hand = hand
            world.camera_works = bool(request.get("camera_works", True))
            world.has_sensor = bool(request.get("has_sensor", True))
            world.realism.frame_rate = frame_rate
            if command:
                getattr(world.controller, command)()
            world.advance(dt)
            seen = world.last_frame
            return {
                "time": world.time,
                "mode": world.controller.mode.value,
                "still": world.controller.is_still,
                "targets": asdict(world.targets),
                "actual": asdict(world.actual),
                "head": world.head,
                "distance": world.measure() if world.has_sensor else None,
                "seen": [seen.x, seen.y] if seen else None,
                "webcam": {
                    "hand": sighting.hand,
                    "landmarks": sighting.landmarks,
                    "fps": sighting.fps,
                    "aspect": sighting.aspect,
                } if sighting else None,
            }

    def _world(self, page: str) -> World:
        if page not in self._worlds:
            self._worlds[page] = World(self._config, self._realism(), seed=len(self._worlds) + 1)
            while len(self._worlds) > MAX_WORLDS:
                self._worlds.popitem(last=False)
        self._worlds.move_to_end(page)
        return self._worlds[page]

    def _realism(self) -> Realism:
        return replace(WEBCAM_REALISM) if self._webcam else Realism()


def _number(value, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected a number")
    return min(high, max(low, value))


def make_server(config: LampConfig, port: int, webcam: WebcamHand | None = None) -> ThreadingHTTPServer:
    simulation = Simulation(config, webcam)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path == "/":
                self._reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif self.path == "/config":
                self._reply_json(200, {**asdict(config), "head_length": HEAD_LENGTH, "webcam": webcam is not None})
            else:
                self._reply_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            # Browsers do not let other sites send this content type here without permission.
            is_json = self.headers.get("Content-Type") == "application/json"
            length = self.headers.get("Content-Length", "")
            if self.path != "/step" or not is_json or not length.isdigit() or int(length) > MAX_BODY:
                self.close_connection = True
                self._reply_json(400, {"error": "bad request"})
                return
            try:
                request = json.loads(self.rfile.read(int(length)))
                if not isinstance(request, dict):
                    raise ValueError("expected an object")
                result = simulation.step(request)
            except ValueError as error:
                self._reply_json(400, {"error": str(error)})
                return
            self._reply_json(200, result)

        def _reply_json(self, status: int, data: dict) -> None:
            self._reply(status, "application/json", json.dumps(data).encode())

        def _reply(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server
