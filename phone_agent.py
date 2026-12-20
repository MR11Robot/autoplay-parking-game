"""Connect the upright phone board to the trained parking policy.

Run without --play to inspect the proposed action. The reader currently
supports the upright 720x1600 layout and stops on unknown queue colors.
"""
import argparse
import subprocess
import time

import cv2
import numpy as np
from sb3_contrib import MaskablePPO

from game import Game, Rules, Spot, MAX_SPOTS
from screen_reader import BLACK, COLOR_NAMES, read_cars, read_queue, read_slots


class ScreenGame(Game):
    """Use the simulator's observation encoder with screen-derived blockers."""

    def blocker_sets(self):
        result = []
        for spot in self.spots:
            result.append({
                j for j, other in enumerate(self.spots)
                if other.stack and other.x == spot.x and other.y < spot.y
            })
        return result

    def blockers(self):
        return [len(blockers) for blockers in self.blocker_sets()]


def make_observation(image, allow_hidden=False):
    cars = read_cars(image)
    if not cars or len(cars) > MAX_SPOTS:
        raise ValueError(f"Unexpected vehicle count: {len(cars)}")
    queue = read_queue(image)
    known = []
    for color in queue:
        if color is None:
            break
        known.append(color)
    if not known:
        raise ValueError("Front passenger color is unknown")
    slots = read_slots(image)
    # The game can show black in addition to the simulator's eight colors.
    # Preserve distinct IDs for queue and parked colors first. An unrelated
    # board color can be represented as unknown when all eight are occupied.
    protected = set(known) | {slot[0] for slot in slots if slot}
    present = protected | {car.color for car in cars if car.color is not None}
    mapping = {color: color for color in present if color != BLACK}
    if BLACK in present:
        free = [i for i in range(8) if i not in mapping.values()]
        if free:
            mapping[BLACK] = free[0]
        else:
            spare = [i for i in range(8) if i not in protected]
            if not spare:
                raise ValueError("Too many active colors for the model")
            victim = 5 if 5 in spare else spare[0]
            mapping.pop(victim, None)
            mapping[BLACK] = victim
    game = ScreenGame(9, 18, Rules(open_slots=4))
    game.slots = [[mapping[slot[0]], slot[1], slot[2]] if slot else None for slot in slots]
    game.queue = [mapping[color] for color in known]
    for car in cars:
        cx, _ = car.center
        lane = round((cx - 75) / 71.25)
        if not 0 <= lane <= 8 or abs(cx - (75 + lane * 71.25)) > 15:
            raise ValueError("Board is outside the calibrated upright layout")
        y = max(0, min(17, round((car.box[1] - 740) / 35)))
        spot = Spot(lane, y, 0, car.length, False)
        encoded = mapping.get(car.color)
        spot.stack = [[encoded or 0, encoded is None, False]]
        game.spots.append(spot)
    game.total_cars = len(cars)
    mask = game.legal()
    parked_colors = {slot[0] for slot in slots if slot}
    free_slots = sum(slot is None for slot in slots)
    front = known[0]
    front_count = next((i for i, color in enumerate(known) if color != front), len(known))
    blockers = game.blocker_sets()
    front_cars = {i for i, car in enumerate(cars) if car.color == front}
    direct_front = {i for i in front_cars if mask[i]}
    reveal_blockers = set().union(*(blockers[i] for i in front_cars |
                                    {i for i, car in enumerate(cars) if car.color is None}))
    for index, car in enumerate(cars):
        # Avoid parking a second car of a color already waiting. Keep the
        # final slot available unless this move can visibly finish a car.
        capacity = Rules().cap(car.length)
        if (car.color not in mapping or car.color in parked_colors or
                (free_slots == 1 and (car.color != front or front_count < capacity))):
            mask[index] = False
        if direct_front and index not in direct_front:
            mask[index] = False
        elif not direct_front and index not in reveal_blockers:
            mask[index] = False
    # Optional: when no car of the front color can move, allow tapping a FREE hidden
    # car to reveal its color, but only while at least two parking slots are open.
    if allow_hidden and not direct_front and free_slots >= 2:
        for index, car in enumerate(cars):
            if (car.color is None or car.color == BLACK) and not blockers[index]:
                mask[index] = True
    return game.observe(), mask, cars


def first_device():
    """Return the serial of the first ready device from `adb devices`, or None."""
    lines = subprocess.check_output(["adb", "devices"], text=True).splitlines()[1:]
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    return None


def adb_command(device, *args):
    # No --device given: always use the first ready device (avoids "more than one device").
    device = device or first_device()
    command = ["adb"]
    if device:
        command += ["-s", device]
    return subprocess.check_output(command + list(args))


def capture(device):
    data = adb_command(device, "exec-out", "screencap", "-p")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode screenshot")
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/live_03/parking_ppo.zip")
    parser.add_argument("--device")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--allow-hidden", action="store_true",
                        help="also allow tapping free hidden (?) cars to reveal them")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    model = MaskablePPO.load(args.model, device="cpu")
    for step in range(args.steps):
        image = capture(args.device)
        try:
            observation, mask, cars = make_observation(image, args.allow_hidden)
        except ValueError:
            cv2.imwrite("last_failed.png", image)  # keep the screen that could not be read
            print("Saved the unreadable screen to last_failed.png", flush=True)
            raise
        if not mask.any():
            raise ValueError("No safe move detected; manual review needed")
        action, _ = model.predict(observation, action_masks=mask, deterministic=True)
        car = cars[int(action)]
        x, y = car.center
        color = "black" if car.color == BLACK else COLOR_NAMES[car.color] if car.color is not None else "unknown"
        print(f"Step {step + 1}: {color} at ({x}, {y}), {len(cars)} detected cars", flush=True)
        if not args.play:
            print("Dry run. Add --play to send the tap.", flush=True)
            break
        adb_command(args.device, "shell", "input", "tap", str(x), str(y))
        time.sleep(3)
        after = capture(args.device)
        remaining = read_cars(after)
        if any(abs(c.center[0] - x) < 15 and abs(c.center[1] - y) < 20 for c in remaining):
            raise ValueError("Vehicle did not move. Stopping.")
    if args.play:
        print("Requested step limit reached.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Stopped: {exc}") from exc