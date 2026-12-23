"""Fast tests: no camera, model or network."""

from types import SimpleNamespace

import numpy as np
import pytest

from lamp_vision import model, preview
from lamp_vision.__main__ import describe, main, run
from lamp_vision.camera import CameraError, parse_source, read_frames
from lamp_vision.hand_tracker import HandReading, reading_from_landmarks

NO_HAND = HandReading(visible=False, captured_at=1.0)


def hand_at(x, y):
    return [SimpleNamespace(x=x, y=y) for _ in range(21)]


def test_position_is_the_palm_centre_and_ignores_fingertips():
    points = hand_at(0.25, 0.75)
    for fingertip in (4, 8, 12, 16, 20):
        points[fingertip] = SimpleNamespace(x=0.9, y=0.1)
    reading = reading_from_landmarks(points, 1.0)
    assert reading.visible
    assert (reading.x, reading.y) == pytest.approx((0.25, 0.75))
    assert reading.position == (reading.x, reading.y)
    assert reading.captured_at == 1.0
    assert len(reading.landmarks) == 21


def test_position_stays_in_range_for_a_hand_cut_off_by_the_frame():
    reading = reading_from_landmarks(hand_at(-0.1, 1.2), 1.0)
    assert (reading.x, reading.y) == (0.0, 1.0)


def test_no_hand_has_no_position():
    assert reading_from_landmarks([], 1.0) == NO_HAND
    assert (NO_HAND.x, NO_HAND.y, NO_HAND.position) == (None, None, None)
    assert describe(NO_HAND) == "no hand visible"


def test_run_reports_every_frame_and_stops_on_request():
    readings = [HandReading(True, 1.0, 0.5, 0.5), NO_HAND, HandReading(True, 1.0, 0.1, 0.1)]
    tracker = SimpleNamespace(track=lambda frame, captured_at: readings[frame])
    seen = []

    def on_reading(frame, reading, fps):
        seen.append(reading)
        return len(seen) < 2

    run([(i, i * 33) for i in range(3)], tracker, on_reading)
    assert seen == readings[:2]


def test_preview_mirrors_the_picture_and_marks_the_hand():
    frame = np.zeros((480, 640, 3), np.uint8)
    image = preview.draw(frame, HandReading(True, 1.0, 0.25, 0.5), fps=30)
    green = np.argwhere((image[60:] == preview.GREEN).all(axis=2))
    assert green[:, 1].mean() == pytest.approx(0.75 * 640, abs=3)
    assert not frame.any(), "the original frame must not be drawn on"


def test_preview_warns_in_red_when_no_hand_is_visible():
    image = preview.draw(np.zeros((480, 640, 3), np.uint8), NO_HAND, fps=30)
    assert (image == preview.RED).all(axis=2).any()
    assert not (image == preview.GREEN).all(axis=2).any()


def test_source_can_be_a_webcam_number_or_a_path():
    assert parse_source("1") == 1
    assert parse_source("http://lamp.local/stream") == "http://lamp.local/stream"


def test_missing_camera_gives_a_clear_error():
    with pytest.raises(CameraError, match="Could not open"):
        next(read_frames("no-such-video.mp4"))


def test_damaged_model_is_rejected(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "hand.task"
    bad.write_bytes(b"not a model")
    with pytest.raises(model.ModelError, match="damaged"):
        model.ensure_model(bad)

    def fail():
        raise model.ModelError("no model")

    monkeypatch.setattr("lamp_vision.__main__.ensure_model", fail)
    assert main(["--no-preview"]) == 1
    assert "no model" in capsys.readouterr().err
