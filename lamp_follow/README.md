# Following a hand

`lamp_follow` turns hand positions into joint targets. `lamp_sim` shows it on a laptop, with a
pretend lamp, camera and hand. Both need only Python 3.9 or newer, with nothing to install.

    python3 -m lamp_sim                                      # a post that slides up
    python3 -m lamp_sim --config configs/folding_arm.json    # the proposed folding arm
    python3 -m unittest discover -s tests -p "test_follow_*.py"

## Following your real hand

`python -m lamp_sim --webcam` replaces the pretend hand with yours. It needs the hand tracking
packages in `requirements.txt`.

Your webcam stands still, but the lamp's camera moves with the head, so webcam positions cannot
go straight to `see()`: the lamp would keep turning. `lamp_sim/webcam.py` places your hand in
the pretend room, as if the webcam stood at the lamp's post, and the pretend camera looks at it.
Distance comes from how large the palm looks, so it is rough. On the real lamp, with the camera
in the head, tracker positions do go straight to `see()`.

## Using it on the lamp

    lamp = FollowController(load_config("lamp.json"))
    lamp.unfold()
    # For each camera frame:
    lamp.see(Hand(x, y), captured_at)      # or lamp.see(None, captured_at)
    # About 50 times a second, whether or not there is a new frame:
    targets = lamp.step(time.monotonic())  # .pan and .tilt in degrees, .extend in metres

`x` and `y` run from 0 to 1 from the top left of the raw image, not mirrored. `captured_at` uses
the same clock as `step`. Call both from one thread. A folding arm uses
`.turn`, `.shoulder` and `.elbow` in place of `.extend`.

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

## Keeping clear of the hand

With no distance sensor, the lamp knows the direction of the hand but not how far away it is. A
sensor in the head is optional: call `lamp.see_distance(metres)` for each reading, or
`lamp.see_distance(None)` when nothing is in range. Below 25 cm the head slowly backs away. Below
32 cm it does not come closer. Folding and unfolding wait. If the sensor falls silent, the arm
freezes and only pan and tilt keep following.

The sensor sees a narrow cone and the arm moves slowly, so it cannot dodge a quick hand. What
matters more is the height the arm works at: see `preferred_tilt` in `configs/folding_arm.json`.

## What is guessed

The webcam's height and field of view and your palm's size, in `lamp_sim/webcam.py`.
Everything marked GUESS in `config.py`: speeds, accelerations, angle limits, retracted height and
delays. `configs/folding_arm.json` copies a mechanism proposal that has not been approved.
The simulation has no weight, wobble or collisions, so it shows the behaviour of the logic, not that the mechanism is safe or strong.
