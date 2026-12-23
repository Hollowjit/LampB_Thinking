"""The follow logic closed in a loop with a pretend lamp and camera."""

import math
import statistics
import unittest
from dataclasses import replace

from lamp_follow import LampConfig, Mode
from lamp_sim.world import Realism, World


def unfolded(config=None, realism=None, seed=1):
    world = World(config, realism, seed)
    world.controller.unfold()
    world.advance(15)
    assert world.controller.mode is Mode.READY
    return world


def circle(t, period=10.0):
    a = 2 * math.pi * t / period
    return 0.6 + 0.12 * math.cos(a), 0.25 * math.sin(a), 0.15


class ClosedLoop(unittest.TestCase):
    def test_centres_a_still_hand_and_then_keeps_still(self):
        for seed in range(5):
            world = unfolded(seed=seed)
            world.hand = (0.6, 0.35, 0.2)
            world.advance(8)
            self.assertIs(world.controller.mode, Mode.FOLLOWING)
            self.assertLess(world.aim_error(), LampConfig().follow.dead_zone_start + 1)
            before = world.targets
            world.advance(5)
            self.assertLess(abs(world.targets.pan - before.pan), 1.5)
            self.assertLess(abs(world.targets.tilt - before.tilt), 1.5)

    def test_keeps_a_moving_hand_in_the_light(self):
        for frame_rate, latency, mean, worst in ((2, 0.45, 11, 20), (5, 0.25, 6, 12), (15, 0.12, 4, 8)):
            with self.subTest(frame_rate=frame_rate):
                world = unfolded(realism=Realism(frame_rate=frame_rate, latency=latency))
                errors = []
                for i in range(1500):
                    world.hand = circle(world.time)
                    world.advance(0.02)
                    if i > 250:
                        errors.append(world.aim_error())
                self.assertIs(world.controller.mode, Mode.FOLLOWING)
                self.assertLess(statistics.mean(errors), mean)
                self.assertLess(max(errors), worst)

    def test_does_not_swing_back_and_forth_when_the_delay_is_misjudged(self):
        # The logic is told 0.15 s, and every frame is stamped 0.15 s late or early.
        for latency in (0.05, 0.3):
            for lag in (0.0, 0.15):
                with self.subTest(latency=latency, lag=lag):
                    world = unfolded(realism=Realism(frame_rate=5, latency=latency, motor_lag=lag, noise=0.0, miss_rate=0.0))
                    see = world.controller.see
                    world.controller.see = lambda hand, captured_at: see(hand)
                    world.hand = (0.5, 0.3, 0.1)
                    world.advance(6)
                    pans = []
                    for _ in range(200):
                        world.advance(0.02)
                        pans.append(world.targets.pan)
                    self.assertLess(max(pans) - min(pans), 1.0)
                    self.assertLess(world.aim_error(), 6)

    def test_height_settles_at_a_useful_angle(self):
        config = LampConfig()
        for hand in ((0.6, 0.0, 0.05), (0.5, 0.1, 0.6)):
            world = unfolded()
            world.hand = hand
            world.advance(20)
            off = abs(world.actual.tilt - config.follow.preferred_tilt)
            self.assertLess(off, config.follow.preferred_tilt_band + 6)

    def test_height_rule_also_works_for_a_leaning_arm(self):
        config = replace(LampConfig(), extend_elevation=35.0, ready_extend=0.2)
        world = unfolded(config)
        world.hand = (1.3, 0.0, 0.1)
        start = abs(world.actual.tilt - config.follow.preferred_tilt)
        world.advance(20)
        self.assertIs(world.controller.mode, Mode.FOLLOWING)
        off = abs(world.actual.tilt - config.follow.preferred_tilt)
        self.assertLess(off, max(start, config.follow.preferred_tilt_band + 6))

    def test_hand_out_of_view_then_back(self):
        world = unfolded()
        world.hand = (0.6, 0.0, 0.1)
        world.advance(3)
        world.hand = None
        world.advance(3)
        self.assertIs(world.controller.mode, Mode.HOLDING)
        world.hand = (0.6, 0.05, 0.1)
        world.advance(1)
        self.assertIs(world.controller.mode, Mode.FOLLOWING)


if __name__ == "__main__":
    unittest.main()
