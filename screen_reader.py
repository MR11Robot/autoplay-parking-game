"""Read the current parking board from a game screenshot."""
from dataclasses import dataclass

import cv2
import numpy as np

# The simulator's color order is RYBPGNVO.
COLOR_NAMES = ("red", "yellow", "blue", "pink", "green", "brown", "violet", "orange")
BLACK = 8
HSV_RANGES = {
    "red": ((0, 7), (168, 179)),
    "yellow": ((23, 35),),
    "blue": ((85, 108),),
    "pink": ((140, 167),),
    "green": ((38, 84),),
    "brown": ((8, 15),),
    "violet": ((110, 139),),
    "orange": ((16, 22),),
}


@dataclass
class DetectedCar:
    color: int | None
    box: tuple[int, int, int, int]
    direction: int
    length: int

    @property
    def center(self):
        x, y, w, h = self.box
        return (x + w // 2, y + h // 2)


def color_masks(hsv):
    hue, sat, val = cv2.split(hsv)
    masks = []
    for name in COLOR_NAMES:
        selected = np.zeros(hue.shape, dtype=bool)
        for low, high in HSV_RANGES[name]:
            selected |= (hue >= low) & (hue <= high)
        selected &= (sat >= 100) & (val >= 95)
        masks.append(selected.astype(np.uint8) * 255)
    return masks


def read_cars(image):
    """Detect colored bodies with a visible white arrow on the board.

    This first reader supports the upright board. Unrecognized arrows and
    hidden vehicles are left out of the action list.
    """
    if image.shape[:2] != (1600, 720):
        raise ValueError("Expected a 720x1600 screenshot")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = color_masks(hsv)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    white = (gray > 220) & (hsv[:, :, 1] < 65)
    cars = []
    kernel = np.ones((5, 5), np.uint8)
    for color, mask in enumerate(masks):
        mask[:720] = 0
        mask[1310:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if not (25 <= w <= 100 and 40 <= h <= 180 and area >= 650):
                continue
            if h < w * 1.15:
                continue
            # A vertical white arrow must have more white pixels near its
            # center than near its sides. The upright layout points upward.
            cx = x + w // 2
            roi = white[y + h // 4:y + 3 * h // 4, max(0, cx - 12):cx + 13]
            if np.count_nonzero(roi) < 35:
                continue
            length = 2 if h < 85 else 3 if h < 110 else 4
            cars.append(DetectedCar(color, (x, y, w, h), 0, length))
    # Include hidden vehicles in the blocking graph.
    dark = ((hsv[:, :, 2] < 65) & (hsv[:, :, 1] < 100)).astype(np.uint8) * 255
    dark[:720] = 0
    dark[1310:] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arrow = np.zeros((36, 30), np.uint8)
    cv2.fillPoly(arrow, [np.array([(15, 1), (1, 17), (10, 17), (10, 34),
                                  (20, 34), (20, 17), (29, 17)])], 255)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 25 <= w <= 70 and 45 <= h <= 155 and cv2.contourArea(contour) >= 800:
            roi = white[max(0, y):y+h, max(0, x):x+w].astype(np.uint8) * 255
            score = 0.0
            if roi.shape[0] >= 36 and roi.shape[1] >= 30:
                score = float(cv2.matchTemplate(roi, arrow, cv2.TM_CCOEFF_NORMED).max())
            cars.append(DetectedCar(BLACK if score >= 0.48 else None,
                                    (x, y, w, h), 0, 2 if h < 90 else 4))
    unique = []
    for car in sorted(cars, key=lambda c: c.box[2] * c.box[3], reverse=True):
        if any(abs(car.center[0] - other.center[0]) < 22 and
               abs(car.center[1] - other.center[1]) < min(car.box[3], other.box[3]) * 0.45
               for other in unique):
            continue
        unique.append(car)
    return sorted(unique, key=lambda car: (car.center[0], car.center[1]))


def read_queue(image):
    """Read visible passenger colors from left to right on the upright UI."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = color_masks(hsv)
    queue = []
    # Passenger heads are spaced approximately 27 pixels apart.
    for x in range(208, 566, 27):
        # Black passengers have a dark head with a yellow outline. The
        # simulator has no separate black color, so keep them unknown.
        head = hsv[366:383, x-5:x+6]
        if np.count_nonzero(head[:, :, 2] < 65) > 90:
            queue.append(BLACK)
            continue
        scores = [np.count_nonzero(mask[365:387, x-7:x+8]) for mask in masks]
        best = int(np.argmax(scores))
        queue.append(best if scores[best] >= 75 else None)
    return queue


def read_slots(image):
    """Return visible parked colors, or raise for an unrecognized parked car."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = color_masks(hsv)
    slots = []
    for x in (175, 250, 330, 405):
        scores = [int(np.count_nonzero(m[475:560, x-18:x+19])) for m in masks]
        best = int(np.argmax(scores))
        if scores[best] >= 900:
            slots.append((best, 4, 0))
        elif np.count_nonzero(hsv[475:560, x-18:x+19, 2] < 65) >= 700:
            slots.append((BLACK, 4, 0))
        else:
            slots.append(None)
    return slots
