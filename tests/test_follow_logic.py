import json
import math
import os
import random
import tempfile
import unittest
from dataclasses import replace

from lamp_follow import ArmConfig, FollowController, Hand, JointTargets, LampConfig, Mode, head_position, load_config
from lamp_follow.carrier import arm_angles
from lamp_follow.geometry import angle_between, bearing, reachable_pan
from lamp_follow.motion import Joint, OneEuroFilter

DT = 0.02
ARM = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "folding_arm.json"))


def run(lamp, seconds, hand=None, start=None, frames=True):
    """Step the controller, showing it a frame every 0.08 s. Returns every set of targets."""
    out = []
    now = lamp._now or 0.0
    for i in range(round(seconds / DT)):
        now += DT
        out.append(lamp.step(now))
        if frames and i % 4 == 0:
            lamp.see(hand, now)
    return out


def ready_lamp(config=None):
    lamp = FollowController(config)
    lamp.step(0.0)
    lamp.unfold()
    run(lamp, 20)
    assert lamp.mode is Mode.READY, lamp.mode
    return lamp


class Geometry(unittest.TestCase):
    camera = LampConfig().camera

    def test_image_centre_is_where_the_head_points(self):
        pan, tilt = bearing(0.5, 0.5, 30, -40, self.camera)
        self.assertAlmostEqual(pan, 30)
        self.assertAlmostEqual(tilt, -40)

    def test_image_edges_match_the_field_of_view(self):
        self.assertAlmostEqual(bearing(1, 0.5, 0, 0, self.camera)[0], -self.camera.horizontal_fov / 2)
        self.assertAlmostEqual(bearing(0.5, 0, 0, 0, self.camera)[1], self.camera.vertical_fov / 2)

    def test_small_angles_are_measured_accurately(self):
        self.assertAlmostEqual(angle_between(0, 0, 0.01, 0), 0.01, places=6)
        self.assertAlmostEqual(angle_between(170, 0, -170, 0), 20)

    def test_pan_goes_the_long_way_round_when_a_limit_is_in_the_way(self):
        joint = LampConfig().pan
        self.assertAlmostEqual(reachable_pan(-140, 140, joint), -140)
        self.assertAlmostEqual(reachable_pan(-170, 140, joint), 150)


class Smoothing(unittest.TestCase):
    def test_steadies_a_still_hand(self):
        rng = random.Random(3)
        f = OneEuroFilter(1.2, 0.04)
        out = [f.update(rng.gauss(0, 1), 0.08) for _ in range(500)][50:]
        self.assertLess(math.sqrt(sum(v * v for v in out) / len(out)), 0.6)

    def test_keeps_up_with_a_moving_hand(self):
        f = OneEuroFilter(1.2, 0.04)
        for i in range(60):
            value = f.update(i * 0.08 * 60, 0.08)
        self.assertLess(59 * 0.08 * 60 - value, 5)


class JointMotion(unittest.TestCase):
    def test_arrives_without_overshoot(self):
        joint = Joint(LampConfig().tilt, 0.0)
        highest = 0.0
        for _ in range(300):
            joint.move_to(40.0, DT)
            highest = max(highest, joint.position)
        self.assertAlmostEqual(joint.position, 40.0, places=2)
        self.assertLessEqual(highest, 40.0 + 1e-9)

    def test_random_orders_never_break_a_limit(self):
        rng = random.Random(7)
        c = LampConfig().pan
        joint = Joint(c, 0.0)
        for _ in range(20000):
            before = joint.velocity
            dt = rng.choice((0.005, 0.02, 0.033, 0.1))
            if rng.random() < 0.1:
                joint.brake(dt)
            else:
                joint.move_to(rng.uniform(-400, 400) if rng.random() < 0.3 else c.max, dt)
            self.assertLessEqual(abs(joint.velocity), c.max_speed + 1e-9)
            self.assertLessEqual(abs(joint.velocity - before), c.max_accel * dt + 1e-9)
            self.assertTrue(c.min <= joint.position <= c.max)

    def test_braking_near_a_limit_never_hits_it_at_speed(self):
        c = LampConfig().pan
        joint = Joint(c, 0.0)
        while joint.position < c.max - 5:
            joint.move_to(1e6, DT)
        while joint.velocity:
            joint.brake(DT)
            self.assertLess(joint.position, c.max)


class Following(unittest.TestCase):
    def test_turns_the_right_way(self):
        for x, y, joint, sign in ((0.9, 0.5, "pan", -1), (0.1, 0.5, "pan", 1), (0.5, 0.1, "tilt", 1), (0.5, 0.9, "tilt", -1)):
            with self.subTest(x=x, y=y):
                lamp = ready_lamp()
                before = getattr(lamp.targets, joint)
                run(lamp, 0.8, Hand(x, y))
                self.assertGreater(sign * (getattr(lamp.targets, joint) - before), 3)

    def test_dead_zone_ignores_a_small_offset(self):
        lamp = ready_lamp()
        before = lamp.targets
        run(lamp, 3, Hand(0.54, 0.47))
        self.assertIs(lamp.mode, Mode.FOLLOWING)
        self.assertEqual(lamp.targets, before)

    def test_one_false_sighting_does_nothing(self):
        lamp = ready_lamp()
        before = lamp.targets
        run(lamp, 0.08, Hand(0.95, 0.5))
        run(lamp, 1)
        self.assertIs(lamp.mode, Mode.READY)
        self.assertEqual(lamp.targets, before)

    def test_a_single_wild_frame_is_ignored(self):
        lamp = ready_lamp()
        run(lamp, 1, Hand(0.5, 0.5))
        before = lamp.targets
        lamp.see(Hand(1.0, 0.5), lamp._now + 0.001)
        run(lamp, 1, Hand(0.5, 0.5))
        self.assertEqual(lamp.targets, before)

    def test_out_of_range_and_nan_positions_count_as_no_hand(self):
        lamp = ready_lamp()
        for bad in (Hand(math.nan, 0.5), Hand(0.5, math.inf), Hand(1.2, 0.5), Hand(0.5, -0.1)):
            run(lamp, 1, bad)
            self.assertIs(lamp.mode, Mode.READY)

    def test_post_rises_for_a_high_hand_and_sinks_for_a_low_one(self):
        for y, sign in ((0.05, 1), (0.95, -1)):
            lamp = ready_lamp()
            before = lamp.targets.extend
            run(lamp, 2, Hand(0.5, y))
            self.assertGreater(sign * (lamp.targets.extend - before), 0.02)

    def test_limits_hold_for_any_input(self):
        post, arm = LampConfig(), ARM
        self.check_limits(post, {"pan": post.pan, "tilt": post.tilt, "extend": post.extend})
        joints = {"turn": arm.arm.turn, "shoulder": arm.arm.shoulder, "elbow": arm.arm.elbow}
        self.check_limits(arm, {"pan": arm.pan, "tilt": arm.tilt, **joints})

    def check_limits(self, config, joints):
        rng = random.Random(11)
        lamp = ready_lamp(config)
        last, last_v = lamp.targets, dict.fromkeys(joints, 0.0)
        now = lamp._now
        commands = (lamp.fold, lamp.unfold, lamp.stop, lamp.resume)
        for _ in range(30000):
            now += DT
            if rng.random() < 0.3:
                hand = None if rng.random() < 0.1 else Hand(rng.random(), rng.random())
                lamp.see(hand, now - rng.uniform(0, 0.3))
            if rng.random() < 0.05:
                lamp.see_distance(rng.choice((None, 0.1, 0.28, 1.0)))
            if rng.random() < 0.005:
                rng.choice(commands)()
            t = lamp.step(now)
            for name, j in joints.items():
                v = (getattr(t, name) - getattr(last, name)) / DT
                self.assertTrue(j.min <= getattr(t, name) <= j.max)
                self.assertLessEqual(abs(v), j.max_speed * 1.0001)
                self.assertLessEqual(abs(v - last_v[name]), j.max_accel * DT * 1.0001)
                last_v[name] = v
            last = t


class FoldingArm(unittest.TestCase):
    def test_angles_put_the_head_where_asked(self):
        config = LampConfig(arm=ArmConfig())
        for reach, rise in ((0.3, 0.0), (0.3, 0.5), (0.15, 0.2), (0.6, 0.0)):
            shoulder, elbow = arm_angles(reach, rise, config.arm.link)
            x, y, z = head_position(config, JointTargets(0, 0, turn=90, shoulder=shoulder, elbow=elbow))
            self.assertAlmostEqual(x, 0)
            self.assertAlmostEqual(y, reach)
            self.assertAlmostEqual(z, config.retracted_height + rise)

    def test_folded_puts_the_head_at_the_top_of_the_post(self):
        config = LampConfig(arm=ArmConfig())
        x, y, z = head_position(config, FollowController(config).targets)
        self.assertAlmostEqual(math.hypot(x, y), 0)
        self.assertAlmostEqual(z, config.retracted_height)

    def test_elbow_stays_open_while_following(self):
        for y in (0.98, 0.02):
            lamp = ready_lamp(ARM)
            low = min(t.elbow for t in run(lamp, 20, Hand(0.5, y)))
            self.assertGreater(low, 25)

    def test_post_turns_for_a_hand_far_to_the_side(self):
        lamp = ready_lamp(ARM)
        for _ in range(15):
            run(lamp, 0.4, Hand(0.05, 0.5))
        self.assertGreater(lamp.targets.turn, 20)
        self.assertGreater(lamp.targets.heading, 90)

    def test_folds_from_a_turned_and_raised_position(self):
        lamp = ready_lamp(ARM)
        run(lamp, 4, Hand(0.05, 0.1))
        lamp.fold()
        run(lamp, 30)
        self.assertIs(lamp.mode, Mode.FOLDED)
        t = lamp.targets
        for value, goal in ((t.turn, 0), (t.shoulder, -90), (t.elbow, 0), (t.pan, 0)):
            self.assertAlmostEqual(value, goal, delta=0.5)


class DistanceSensor(unittest.TestCase):
    def heights(self, config, reading, seconds, hand=None):
        """Head heights while the sensor reports `reading`, a number, None, or "silent"."""
        lamp = ready_lamp(config)
        run(lamp, 1, Hand(0.5, 0.5))
        lamp.see_distance(None)
        out = [head_position(config, lamp.targets)[2]]
        for _ in range(round(seconds / 0.08)):
            if reading != "silent":
                lamp.see_distance(reading)
            out.append(head_position(config, run(lamp, 0.08, hand or Hand(0.5, 0.5))[-1])[2])
        return out

    def test_backs_away_from_something_near(self):
        for config in (ARM, LampConfig()):
            heights = self.heights(config, 0.15, 2)
            self.assertGreater(heights[-1], heights[0] + 0.05)

    def test_does_not_come_closer_when_nearly_too_near(self):
        low_hand = Hand(0.5, 0.95)
        steep = replace(ARM, ready_tilt=-50.0, follow=replace(ARM.follow, preferred_tilt=-50.0))
        for config in (steep, LampConfig()):
            free = self.heights(config, None, 3, low_hand)
            limited = self.heights(config, 0.29, 3, low_hand)
            self.assertLess(free[-1], free[0] - 0.02)
            self.assertAlmostEqual(limited[-1], limited[0], delta=0.002)

    def test_a_silent_or_broken_sensor_freezes_the_arm(self):
        for reading in ("silent", math.nan, -1.0):
            heights = self.heights(ARM, reading, 4, Hand(0.5, 0.05))
            self.assertAlmostEqual(heights[-1], heights[len(heights) // 2], delta=0.001)

    def test_folding_waits_for_the_way_to_clear(self):
        lamp = ready_lamp(ARM)
        lamp.fold()
        for _ in range(200):
            lamp.see_distance(0.1)
            run(lamp, 0.1)
        self.assertIs(lamp.mode, Mode.FOLDING)
        for _ in range(300):
            lamp.see_distance(None)
            run(lamp, 0.1)
        self.assertIs(lamp.mode, Mode.FOLDED)


class HandLeaves(unittest.TestCase):
    def test_short_gap_does_not_interrupt(self):
        lamp = ready_lamp()
        run(lamp, 1, Hand(0.5, 0.5))
        run(lamp, 1.0)
        self.assertIs(lamp.mode, Mode.FOLLOWING)

    def test_finishes_the_turn_holds_then_returns_slowly(self):
        config = LampConfig()
        lamp = ready_lamp(config)
        run(lamp, 0.4, Hand(0.95, 0.5))
        run(lamp, 4)
        self.assertIs(lamp.mode, Mode.HOLDING)
        held = lamp.targets
        self.assertLess(held.pan, -20)
        run(lamp, 10)
        self.assertEqual(lamp.targets, held)
        path = run(lamp, 20)
        self.assertIs(lamp.mode, Mode.READY)
        self.assertAlmostEqual(lamp.targets.pan, config.ready_pan, delta=0.5)
        fastest = max(abs(b.pan - a.pan) / DT for a, b in zip(path, path[1:]))
        self.assertLessEqual(fastest, config.pan.max_speed * config.slow_scale * 1.0001)

    def test_a_dead_camera_counts_as_hand_gone(self):
        lamp = ready_lamp()
        run(lamp, 1, Hand(0.9, 0.5))
        run(lamp, 3, frames=False)
        self.assertIs(lamp.mode, Mode.HOLDING)
        self.assertTrue(lamp.is_still)

    def test_frames_older_than_the_timeout_are_ignored(self):
        lamp = ready_lamp()
        for i in range(100):
            now = lamp._now + DT
            lamp.step(now)
            lamp.see(Hand(0.9, 0.5), now - 2.0)
        self.assertIs(lamp.mode, Mode.READY)

    def test_picks_the_hand_up_again(self):
        lamp = ready_lamp()
        run(lamp, 1, Hand(0.5, 0.5))
        run(lamp, 2)
        self.assertIs(lamp.mode, Mode.HOLDING)
        run(lamp, 0.5, Hand(0.5, 0.5))
        self.assertIs(lamp.mode, Mode.FOLLOWING)

    def test_folds_by_itself_only_when_configured(self):
        lamp = ready_lamp()
        run(lamp, 120)
        self.assertIs(lamp.mode, Mode.READY)
        config = LampConfig()
        lamp = ready_lamp(replace(config, follow=replace(config.follow, fold_after=30.0)))
        run(lamp, 60)
        self.assertIs(lamp.mode, Mode.FOLDED)


class FoldAndStop(unittest.TestCase):
    def test_stays_folded_until_told(self):
        lamp = FollowController()
        run(lamp, 5, Hand(0.9, 0.5))
        self.assertIs(lamp.mode, Mode.FOLDED)
        self.assertEqual(lamp.targets.extend, 0.0)

    def test_unfold_rises_before_the_head_swings_out(self):
        config = LampConfig()
        lamp = FollowController(config)
        lamp.step(0.0)
        self.assertTrue(lamp.unfold())
        for t in run(lamp, 15):
            if t.tilt < config.folded_tilt - 0.01:
                self.assertAlmostEqual(t.extend, config.ready_extend, delta=0.002)
        self.assertIs(lamp.mode, Mode.READY)

    def test_fold_lines_the_head_up_before_sinking(self):
        config = LampConfig()
        lamp = ready_lamp(config)
        run(lamp, 1, Hand(0.9, 0.5))
        start = lamp.targets.extend
        self.assertTrue(lamp.fold())
        for t in run(lamp, 20):
            if t.extend < start - 0.05:
                self.assertAlmostEqual(t.tilt, config.folded_tilt, delta=0.2)
                self.assertAlmostEqual(t.pan, 0.0, delta=0.4)
        self.assertIs(lamp.mode, Mode.FOLDED)
        self.assertAlmostEqual(lamp.targets.extend, 0.0, delta=0.002)

    def test_stop_brakes_gently_and_stays_stopped(self):
        config = LampConfig()
        lamp = ready_lamp(config)
        run(lamp, 0.8, Hand(0.98, 0.1))
        self.assertFalse(lamp.is_still)
        lamp.stop()
        path = [lamp.targets] + run(lamp, 1.5, Hand(0.98, 0.1))
        self.assertGreater(abs(path[1].pan - path[0].pan), 0)  # Not an instant halt.
        self.assertTrue(lamp.is_still)
        held = lamp.targets
        self.assertFalse(lamp.fold())
        self.assertFalse(lamp.unfold())
        run(lamp, 60, Hand(0.1, 0.9))
        self.assertEqual(lamp.targets, held)
        self.assertIs(lamp.mode, Mode.STOPPED)

    def test_resume_waits_for_a_hand_instead_of_lurching(self):
        lamp = ready_lamp()
        run(lamp, 0.8, Hand(0.98, 0.5))
        lamp.stop()
        run(lamp, 2)
        held = lamp.targets
        self.assertTrue(lamp.resume())
        run(lamp, 5)
        self.assertIs(lamp.mode, Mode.HOLDING)
        self.assertEqual(lamp.targets, held)

    def test_resume_carries_on_folding(self):
        lamp = ready_lamp()
        lamp.fold()
        run(lamp, 1)
        lamp.stop()
        run(lamp, 2)
        lamp.resume()
        run(lamp, 20)
        self.assertIs(lamp.mode, Mode.FOLDED)

    def test_a_pause_in_the_program_does_not_cause_a_jump(self):
        lamp = ready_lamp()
        run(lamp, 0.8, Hand(0.98, 0.5))
        before = lamp.targets
        after = lamp.step(lamp._now + 30)
        self.assertLess(abs(after.pan - before.pan), 70 * 0.1 + 1e-6)
        same = lamp.step(lamp._now - 5)
        self.assertEqual(same, after)


class Config(unittest.TestCase):
    def load(self, data):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lamp.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            return load_config(path)

    def test_overrides_only_what_is_named(self):
        c = self.load({"retracted_height": 0.3, "pan": {"max_speed": 20}, "follow": {"fold_after": 60}})
        self.assertEqual((c.retracted_height, c.pan.max_speed, c.follow.fold_after), (0.3, 20, 60))
        self.assertEqual(c.tilt, LampConfig().tilt)

    def test_rejects_mistakes(self):
        for bad in ({"pann": {}}, {"pan": {"max_speed": 0}}, {"pan": 3}, {"slow_scale": "fast"},
                    {"ready_tilt": -90}, {"follow": {"return_after": None}}, {"extend": {"max": -1}}, {"arm": {"link": 0.1}}, {"arm": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load(bad)


if __name__ == "__main__":
    unittest.main()
