# LampB_Thinking

A smart lamp with a camera in its head that follows your hand.

## Hand tracking

Finds one hand in a webcam picture and reports where it is. This is a first
version for a laptop.

### Run it

You need Python 3 (tested with 3.13) and a webcam. In this folder:

```sh
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m lamp_vision
```

The first run downloads the 8 MB hand model. After that it works offline, and the
camera pictures never leave your computer.

A window opens with a green ring on your palm and its position. When no hand is
visible it says **NO HAND VISIBLE** in red. Press `q` to quit.

| Option | Effect |
| --- | --- |
| `--source 1` | Use another webcam |
| `--source clip.mp4` | Use a video file or a stream URL |
| `--no-preview` | Print a line per frame instead of opening a window |

If it does not start:

- **macOS:** allow your terminal under System Settings > Privacy & Security >
  Camera.
- **Intel Mac:** use Python 3.9 to 3.12. An older MediaPipe (0.10.21) is installed,
  because newer versions have no Intel Mac build.
- **Linux, `libEGL.so.1` or `libGLESv2` missing:** `sudo apt install libegl1 libgles2`.

### Use it from lamp code

The tracker knows nothing about windows or motors:

```python
from lamp_vision import HandTracker
from lamp_vision.camera import read_frames
from lamp_vision.model import ensure_model

with HandTracker(ensure_model()) as tracker:
    for frame, captured_at in read_frames(0):
        reading = tracker.track(frame, captured_at)
        if reading.position is None:
            ...  # no hand in this frame
        else:
            x, y = reading.position
```

- `x` runs from 0 at the left to 1 at the right, `y` from 0 at the top to 1 at the
  bottom, as the camera sees it. Only the preview picture is mirrored.
- The position is the palm centre. It is `None` when no hand is visible, never an
  old value.
- `captured_at` is when the frame arrived, in `time.monotonic()` seconds.
- Readings are not smoothed, and a hand can be missed for a frame or two. The code
  that moves the lamp should allow for both.
- If two hands are visible, it follows one, and you cannot choose which.

### Test it

No camera needed:

```sh
pip install -r requirements-dev.txt
python -m pytest
```

The tests in `test_real_model.py` download the model and a test photo the first
time, and are skipped if they cannot.

## Raspberry Pi

**Nothing here has been run on a Pi. The frame rates are estimates.**

| Board | Does MediaPipe install? | Tracking on the board |
| --- | --- | --- |
| Pi 3 Model B (likely the one we have, not confirmed) | Yes, on 64-bit Raspberry Pi OS | About 3 to 6 fps (estimate), 1 GB memory |
| Pi Zero 2 W | Yes, on 64-bit Raspberry Pi OS | About 2 to 5 fps (estimate), 512 MB memory is tight |
| Pi 2 Model B v1.2 | Yes, on 64-bit Raspberry Pi OS | About 2 to 5 fps (estimate) |
| Pi 2 Model B v1.0 or v1.1 | No, its processor is 32-bit only | Not possible with this library |

The version is printed on the Pi 2's circuit board.

Where this comes from:

- MediaPipe publishes [ARM Linux builds](https://pypi.org/project/mediapipe/#files)
  for 64-bit only, and its maintainers
  [confirm 32-bit is not supported](https://github.com/google-ai-edge/mediapipe/issues/4673).
- [Raspberry Pi's processor list](https://www.raspberrypi.com/documentation/computers/processors.html)
  gives the 32-bit Cortex-A7 for early Pi 2 boards, and the 64-bit Cortex-A53 for
  later ones, the Pi 3 and the Zero 2 W.
- The estimate starts from [about 14 fps for one hand](https://github.com/Physicslibrary/Raspberry-Pi-MediaPipe-Experiment)
  reported by someone else on a Pi 4, with an older MediaPipe. It assumes these
  boards are roughly two to seven times slower.
- Tracking used about 200 MB of memory on a 64-bit PC.

### Suggested setup

Let the Pi send the camera picture over the network and drive the motors, and run
the tracking on a laptop with `--source http://<pi address>/<stream>`. This works
with any of these boards. The Pi's side of it is not written yet.

If the lamp must work without a laptop, a Pi 4 or 5 is the simple answer. On the
boards above, following a brightly coloured marker or glove is much lighter work
than recognising a hand.

`--source 0` expects a USB webcam. A ribbon-cable Pi camera would need extra code.
