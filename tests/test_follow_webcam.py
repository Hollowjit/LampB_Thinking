"""A webcam hand placed in the pretend room. Needs no camera, model or extra packages."""

import math
import os
import unittest
from types import SimpleNamespace

from lamp_follow import load_config
from lamp_sim.server import Simulation
from lamp_sim.webcam import FURTHEST, LOWEST, MAX_AGE, NEAREST, PALM_LENGTH, WEBCAM_FOV, WEBCAM_HEIGHT, WebcamHand

ARM = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "folding_arm.json"))
WIDTH, HEIGHT = 640, 480
FRAME = SimpleNamespace(shape=(HEIGHT, WIDTH, 3))


def reading(point, time):
    """What the tracker reports for an upright palm at this point in the room."""
    away, left, up = point
    scale = WIDTH / 2 / math.tan(math.radians(WEBCAM_FOV) / 2) / away  # Pixels per metre.
    x, y = 0.5 - left * scale / WIDTH, 0.5 - (up - WEBCAM_HEIGHT) * scale / HEIGHT
    half = PALM_LENGTH / 2 * scale / HEIGHT
    landmarks = [(x, y)] * 21
    landmarks[0], landmarks[9] = (x, y + half), (x, y - half)
    return SimpleNamespace(visible=True, x=x, y=y, landmarks=tuple(landmarks), captured_at=time)


def nothing(time):
    return SimpleNamespace(visible=False, x=None, y=None, landmarks=(), captured_at=time)


class Webcam(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.webcam = WebcamHand(clock=lambda: self.now)

    def show(self, point):
        self.webcam.update(FRAME, reading(point, self.now) if point else nothing(self.now), 25.0)
        return self.webcam.latest().hand

    def assertAt(self, hand, point):
        for a, b in zip(hand, point):
            self.assertAlmostEqual(a, b, places=6)

    def test_puts_the_hand_where_it_really_is(self):
        for point in ((0.6, 0.0, 0.3), (0.5, 0.2, 0.4), (0.75, -0.3, 0.1)):
            self.now += 1
            self.assertAt(self.show(point), point)

    def test_impossible_places_are_kept_in_reach(self):
        self.assertEqual(self.show((0.05, 0, 0.3))[0], NEAREST)
        self.now += 1
        self.assertEqual(self.show((9, 0, 0.3))[0], FURTHEST)
        self.now += 1
        self.assertEqual(self.show((0.8, 0, -0.1))[2], LOWEST)

    def test_a_flicker_in_size_moves_the_hand_only_a_little(self):
        self.show((0.6, 0, 0.3))
        self.now += 0.04
        self.assertLess(self.show((0.8, 0, 0.3))[0], 0.65)

    def test_a_lost_hand_or_a_frozen_camera_leaves_no_hand(self):
        self.assertIsNotNone(self.show((0.6, 0, 0.3)))
        self.assertIsNone(self.show(None))
        self.show((0.6, 0, 0.3))
        self.now += MAX_AGE + 0.1
        self.assertIsNone(self.webcam.latest().hand)

    def follow(self, simulation, path, seconds):
        for i in range(round(seconds / 0.04)):
            self.now += 0.04
            self.show(path(i * 0.04))
            state = simulation.step({"page": "a", "dt": 0.04, "hand": [0, 0, 0]})
        return state

    def test_the_arm_follows_the_webcam_and_not_the_page(self):
        simulation = Simulation(ARM, self.webcam)
        simulation.step({"page": "a", "command": "unfold"})
        self.assertEqual(self.follow(simulation, lambda t: None, 25)["mode"], "ready")
        for side in (0.25, -0.25):
            state = self.follow(simulation, lambda t: (0.6, side, 0.3), 10)
            self.assertEqual(state["mode"], "following")
            # Centred in the lamp's own view: it settled instead of turning on and on.
            self.assertAlmostEqual(state["seen"][0], 0.5, delta=0.1)
            self.assertAlmostEqual(state["seen"][1], 0.5, delta=0.15)
        self.assertEqual(self.follow(simulation, lambda t: None, 3)["mode"], "holding")

    def test_the_arm_keeps_up_with_a_moving_hand(self):
        simulation = Simulation(ARM, self.webcam)
        simulation.step({"page": "a", "command": "unfold"})
        self.follow(simulation, lambda t: None, 25)
        path = lambda t: (0.6 + 0.1 * math.sin(t * 0.7), 0.25 * math.sin(t), 0.3 + 0.15 * math.sin(t * 0.5))
        self.follow(simulation, path, 5)
        modes = {self.follow(simulation, lambda t, at=5 + i: path(at + t), 1)["mode"] for i in range(40)}
        self.assertEqual(modes, {"following"})


if __name__ == "__main__":
    unittest.main()
