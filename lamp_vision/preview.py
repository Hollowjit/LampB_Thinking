"""Draw readings on frames and show them in a window."""

import cv2

from .hand_tracker import HandReading

WINDOW = "Lamp hand tracking (q to quit)"
GREEN = (80, 220, 80)
RED = (60, 60, 240)
WHITE = (255, 255, 255)


def draw(frame, reading: HandReading, fps: float):
    """Return a mirrored copy of the frame with the reading drawn on it.

    Only the picture is mirrored, so that it behaves like a mirror to the person
    in front of it. The printed coordinates remain the camera's own.
    """
    image = cv2.flip(frame, 1)
    height, width = image.shape[:2]

    def pixel(x, y):
        return round((1 - x) * (width - 1)), round(y * (height - 1))

    if reading.visible:
        for x, y in reading.landmarks:
            cv2.circle(image, pixel(x, y), 3, WHITE, -1)
        cv2.circle(image, pixel(reading.x, reading.y), 12, GREEN, 3)
        status, colour = f"HAND  x={reading.x:.2f}  y={reading.y:.2f}", GREEN
    else:
        status, colour = "NO HAND VISIBLE", RED

    cv2.rectangle(image, (0, 0), (width, 36), (0, 0, 0), -1)
    cv2.putText(image, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    cv2.putText(
        image, f"{fps:.0f} fps", (width - 90, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1
    )
    return image


def show(image) -> bool:
    """Show an image. Return False once the person quits or closes the window."""
    cv2.imshow(WINDOW, image)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        return False
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1


def close() -> None:
    cv2.destroyAllWindows()
