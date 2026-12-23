"""The follow logic closed in a loop with a pretend lamp and camera."""

import math
import os
import statistics
import unittest
from dataclasses import replace

from lamp_follow import LampConfig, Mode, load_config
from lamp_sim.world import HEAD_LENGTH, Realism, World


ARM = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "folding_arm.json"))


def unfolded(config=None, realism=None, seed=1, sensor=True):
    world = World(config, realism, seed)
    world.has_sensor = sensor
    world.controller.unfold()
    world.advance(20)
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

    def test_folding_arm_keeps_a_rising_hand_and_stays_clear_of_it(self):
        for sensor in (False, True):
            with self.subTest(sensor=sensor):
                world = unfolded(ARM, sensor=sensor)
                lost, gaps = 0, []
                for i in range(4000):
                    t = i * 0.02
                    world.hand = (0.6 + 0.14 * math.cos(t * 0.45), 0.42 * math.sin(t * 0.45), 0.32 - 0.22 * math.cos(t * 0.19))
                    world.advance(0.02)
                    lost += world.controller.mode is not Mode.FOLLOWING
                    gaps.append(world.gap())
                self.assertLess(lost / 4000, 0.02)
                self.assertGreater(min(gaps), 0.4)

    def test_sensor_backs_the_arm_away_from_a_hand_raised_slowly_to_it(self):
        gaps = {}
        for sensor in (False, True):
            world = unfolded(ARM, sensor=sensor)
            world.hand = (0.55, 0.0, 0.3)
            world.advance(4)
            forward = world.axes()[0]
            goal = tuple(h + (HEAD_LENGTH + 0.12) * f for h, f in zip(world.head, forward))
            while (left := math.dist(world.hand, goal)) > 0.001:
                k = min(1.0, 0.05 * 0.02 / left)  # 5 cm a second.
                world.hand = tuple(h + k * (g - h) for h, g in zip(world.hand, goal))
                world.advance(0.02)
            world.advance(3)
            gaps[sensor] = world.gap()
        self.assertLess(gaps[False], 0.2)
        self.assertGreater(gaps[True], 0.25)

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
