# Following a hand

`lamp_follow` turns hand positions into joint targets. `lamp_sim` shows it on a laptop, with a
pretend lamp, camera and hand. Both need only Python 3.9 or newer, with nothing to install.

    python3 -m lamp_sim                                      # a post that slides up
    python3 -m lamp_sim --config configs/folding_arm.json    # the proposed folding arm
    python3 -m unittest discover -s tests -p "test_follow_*.py"

## Using it on the lamp

    lamp = FollowController(load_config("lamp.json"))
    lamp.unfold()
    # For each camera frame:
    lamp.see(Hand(x, y), captured_at)      # or lamp.see(None, captured_at)
    # About 50 times a second, whether or not there is a new frame:
    targets = lamp.step(time.monotonic())  # .pan and .tilt in degrees, .extend in metres

`x` and `y` run from 0 to 1 from the top left of the raw image, not mirrored. `captured_at` uses
the same clock as `step`. Call both from one thread. For a folding arm,
`arm_angles(targets.extend, ...)` gives the shoulder and elbow angles.

The lamp must be folded when the program starts, because nothing measures where the joints are.

## What it does

- **Smoothing:** a One Euro filter, on the hand's direction in the room rather than in the image.
  The camera moves with the head, so image positions alone would make the lamp chase itself.
- **Dead zone:** starts moving when the hand is 5° off centre, settles within 1°.
- **Limits:** every joint has position, speed and acceleration limits. They hold for any input.
- **Extension:** moves only when the light would hit the hand too steeply or too flat.
- **Hand gone:** rides out gaps of up to 1.2 s, finishes turning to where the hand was last seen,
  holds still for 20 s, then returns slowly to the waiting pose. It folds itself only if
  `follow.fold_after` is set.
- **Fold and unfold:** the head lines up with the post before it retracts. Unfolding is the reverse.
- **Stop:** `stop()` brakes every joint within its acceleration limit and holds until `resume()`.

`stop()` is not an emergency stop. It needs the program running and the motors powered. The real
lamp also needs a switch that cuts motor power, joints that do not drop when it does, and a motor
driver that holds still if targets stop arriving.

## Known gap: no sense of distance

The logic knows the direction of the hand but not how far away it is. With the folding arm, a hand
held near the height of the head makes the arm reach towards it, which could touch the hand and
often loses sight of it. Before real motors move, the tracker should also report the size of the
hand in the image, so that the lamp can keep its distance.

## What is guessed

Everything marked GUESS in `config.py`: speeds, accelerations, angle limits, retracted height and
delays. `configs/folding_arm.json` copies a mechanism proposal that has not been approved. It keeps
the post's own turn still and lets the head do the turning. The simulation has no weight, wobble
or collisions, so it shows the behaviour of the logic, not that the mechanism is safe or strong.
