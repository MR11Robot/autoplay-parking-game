"""Parking Jam simulator (simplified grid version) - pure Python.

Confirmed rules (fixed): a car moves in the direction of its arrow and is blocked if
anything is in front of it; passengers must match the car color and board in queue order;
a car only leaves once it is full.
Uncertain rules all live in `Rules` so they are easy to change.
"""
import random
from dataclasses import dataclass

import numpy as np

MAX_SPOTS = 24   # max number of car spots on the board (a garage counts as one spot)
MAX_COLORS = 8
MAX_SLOTS = 8
QUEUE_RUNS = 8

SPOT_F = 19 + MAX_COLORS  # 14 base features + 5 planning features
SLOT_F = MAX_COLORS + 3
RUN_F = MAX_COLORS + 1
OBS_DIM = MAX_SPOTS * SPOT_F + MAX_SLOTS * SLOT_F + QUEUE_RUNS * RUN_F + MAX_COLORS + 3

DX = (0, 1, 0, -1)  # 0=up 1=right 2=down 3=left
DY = (-1, 0, 1, 0)

# Rewards (tunable)
R_STEP, R_PASSENGER, R_CAR_DONE = -0.01, 0.02, 0.3
R_WIN, R_LOSE, R_INVALID = 3.0, -3.0, -0.05

LETTERS = "RYBPGNVO"  # red yellow blue pink green brown violet orange
ARROWS = "^>v<"


@dataclass
class Rules:
    caps: tuple = (4, 6, 10)   # passengers per car by length 2/3/4 (first is confirmed, rest are guesses)
    open_slots: int = 4        # open parking slots
    reveal_slack: int = 0      # hidden car is revealed when <= this many blocked cells remain ahead of it

    def cap(self, length):
        return self.caps[min(max(length, 2), 4) - 2]


@dataclass
class GenParams:
    w: int = 7
    h: int = 7
    n_spots: int = 8
    n_colors: int = 4
    n_garages: int = 0
    garage_depth: int = 2      # max extra cars inside a garage
    hidden_prob: float = 0.0
    big_prob: float = 0.0
    queue_swaps: int = 0       # shuffles queue order (harder, but removes the solvability guarantee)


class Spot:
    __slots__ = ("x", "y", "dir", "len", "garage", "stack", "cells")

    def __init__(self, x, y, d, length, garage):
        self.x, self.y, self.dir, self.len, self.garage = x, y, d, length, garage
        self.stack = []  # each item is [color, hidden, revealed]; stack[0] is the current car
        self.cells = [(x - DX[d] * k, y - DY[d] * k) for k in range(length)]  # cells[0] = head (front)


class Game:
    def __init__(self, w, h, rules):
        self.w, self.h, self.rules = w, h, rules
        self.spots = []
        self.slots = [None] * max(1, min(rules.open_slots, MAX_SLOTS))  # [color, cap, boarded]
        self.queue = []
        self.qhead = 0
        self.total_cars = 0
        self.done = self.won = False
        self.steps = 0
        self.solution = []
        self.solution_valid = True
        self._occ = None
        self._blk = None

    # ---------- geometry ----------
    def _inside(self, x, y):
        return 0 <= x < self.w and 0 <= y < self.h

    def _invalidate(self):
        self._occ = self._blk = None

    def occupancy(self):
        if self._occ is None:
            occ = [-1] * (self.w * self.h)
            for i, s in enumerate(self.spots):
                if s.stack:
                    for cx, cy in s.cells:
                        occ[cx + cy * self.w] = i
            self._occ = occ
        return self._occ

    def blockers(self):
        """Number of occupied cells in front of each spot, up to the board edge."""
        if self._blk is None:
            occ, w, h = self.occupancy(), self.w, self.h
            blk = []
            for s in self.spots:
                dx, dy = DX[s.dir], DY[s.dir]
                x, y, n = s.x + dx, s.y + dy, 0
                while 0 <= x < w and 0 <= y < h:
                    if occ[x + y * w] >= 0:
                        n += 1
                    x += dx
                    y += dy
                blk.append(n)
            self._blk = blk
        return self._blk

    def blocker_sets(self):
        """For each spot: set of OTHER spots that currently sit in its path."""
        occ, w, h = self.occupancy(), self.w, self.h
        res = []
        for i, s in enumerate(self.spots):
            dx, dy = DX[s.dir], DY[s.dir]
            x, y, bs = s.x + dx, s.y + dy, set()
            while 0 <= x < w and 0 <= y < h:
                j = occ[x + y * w]
                if j >= 0 and j != i:
                    bs.add(j)
                x += dx
                y += dy
            res.append(bs)
        return res

    def _free_slot(self):
        for i, s in enumerate(self.slots):
            if s is None:
                return i
        return None

    def _reveal_update(self):
        blk = self.blockers()
        for i, s in enumerate(self.spots):
            if s.stack and blk[i] <= self.rules.reveal_slack:
                s.stack[0][2] = True

    def legal(self):
        m = np.zeros(MAX_SPOTS, dtype=bool)
        if self.done or self._free_slot() is None:
            return m
        blk = self.blockers()
        for i, s in enumerate(self.spots):
            m[i] = bool(s.stack) and blk[i] == 0
        return m

    # ---------- gameplay ----------
    def _board(self):
        r = 0.0
        while self.qhead < len(self.queue):
            c = self.queue[self.qhead]
            j = next((j for j, p in enumerate(self.slots) if p and p[0] == c and p[2] < p[1]), None)
            if j is None:
                break
            p = self.slots[j]
            p[2] += 1
            self.qhead += 1
            r += R_PASSENGER
            if p[2] == p[1]:
                self.slots[j] = None  # car is full and leaves
                r += R_CAR_DONE
        return r

    def step(self, a):
        """Returns (reward, done)."""
        if self.done:
            return 0.0, True
        if not (0 <= a < MAX_SPOTS) or not self.legal()[a]:
            return R_INVALID, False
        self.steps += 1
        slot = self._free_slot()
        spot = self.spots[a]
        spec = spot.stack.pop(0)
        self.slots[slot] = [spec[0], self.rules.cap(spot.len), 0]
        self._invalidate()
        r = R_STEP + self._board()
        self._reveal_update()
        if all(not s.stack for s in self.spots) and all(s is None for s in self.slots):
            self.done = self.won = True
            r += R_WIN
        elif not self.legal().any():  # all slots full (or deadlock) = loss
            self.done = True
            r += R_LOSE
        return r, self.done

    # ---------- level generation ----------
    @staticmethod
    def generate(seed, p=None, rules=None):
        p, rules = p or GenParams(), rules or Rules()
        rng = random.Random(seed)
        g = Game(p.w, p.h, rules)
        g.solution_valid = p.queue_swaps == 0
        n_spots = max(1, min(p.n_spots, MAX_SPOTS))
        n_colors = max(1, min(p.n_colors, MAX_COLORS))
        occ = [-1] * (p.w * p.h)

        # 1) Place spots one by one; each one has a clear path when placed,
        #    so the reverse placement order is a guaranteed physical solution.
        tries = 0
        while len(g.spots) < n_spots and tries < 3000:
            tries += 1
            want_garage = sum(s.garage for s in g.spots) < p.n_garages and tries < 1500
            best = None
            for _ in range(5):
                length = 3 + rng.randrange(2) if rng.random() < p.big_prob else 2
                d = rng.randrange(4)
                cand = Spot(rng.randrange(p.w), rng.randrange(p.h), d, length, want_garage)
                if not all(g._inside(x, y) and occ[x + y * p.w] < 0 for x, y in cand.cells):
                    continue
                if want_garage:  # garage: its back must touch the board edge
                    tx, ty = cand.cells[-1]
                    if g._inside(tx - DX[d], ty - DY[d]):
                        continue
                x, y, clear = cand.x + DX[d], cand.y + DY[d], True
                while g._inside(x, y):
                    if occ[x + y * p.w] >= 0:
                        clear = False
                        break
                    x, y = x + DX[d], y + DY[d]
                if not clear:
                    continue
                body, score = set(cand.cells), 0  # prefer candidates that block more existing cars
                for s in g.spots:
                    x, y = s.x + DX[s.dir], s.y + DY[s.dir]
                    while g._inside(x, y):
                        if (x, y) in body:
                            score += 1
                            break
                        x, y = x + DX[s.dir], y + DY[s.dir]
                if best is None or score > best[0]:
                    best = (score, cand)
            if best:
                s = best[1]
                depth = 2 + rng.randrange(max(1, p.garage_depth)) if s.garage else 1
                for _ in range(depth):
                    s.stack.append([rng.randrange(n_colors), rng.random() < p.hidden_prob, False])
                for x, y in s.cells:
                    occ[x + y * p.w] = len(g.spots)
                g.total_cars += depth
                g.spots.append(s)

        # 2) Run a random reference solution; the passenger queue follows its order,
        #    so every level is solvable (when queue_swaps == 0).
        counts = [len(s.stack) for s in g.spots]
        colors = [[c[0] for c in s.stack] for s in g.spots]
        chunks = []
        while True:
            o = [-1] * (p.w * p.h)
            for i, s in enumerate(g.spots):
                if counts[i]:
                    for x, y in s.cells:
                        o[x + y * p.w] = i
            free = []
            for i, s in enumerate(g.spots):
                if not counts[i]:
                    continue
                x, y, ok = s.x + DX[s.dir], s.y + DY[s.dir], True
                while g._inside(x, y):
                    if o[x + y * p.w] >= 0:
                        ok = False
                        break
                    x, y = x + DX[s.dir], y + DY[s.dir]
                if ok:
                    free.append(i)
            if not free:
                break
            i = rng.choice(free)
            g.solution.append(i)
            chunks.append((colors[i].pop(0), rules.cap(g.spots[i].len)))
            counts[i] -= 1
        if len(chunks) > 1:
            for _ in range(p.queue_swaps):
                k = rng.randrange(len(chunks) - 1)
                chunks[k], chunks[k + 1] = chunks[k + 1], chunks[k]
        for c, n in chunks:
            g.queue.extend([c] * n)
        g._invalidate()
        g._reveal_update()
        return g

    # ---------- observation ----------
    def observe(self):
        out = np.zeros(OBS_DIM, dtype=np.float32)
        blk = self.blockers()
        wm, hm = max(self.w - 1, 1), max(self.h - 1, 1)
        front = self.queue[self.qhead] if self.qhead < len(self.queue) else -1
        parked = {p[0] for p in self.slots if p and p[2] < p[1]}
        # planning features: blocking graph + where each color shows up in the queue
        bsets = self.blocker_sets()
        cur = [(sp.stack[0][0] if sp.stack and (not sp.stack[0][1] or sp.stack[0][2]) else -1) for sp in self.spots]
        run_of, ri, qi = {}, 0, self.qhead
        while qi < len(self.queue) and ri < QUEUE_RUNS:
            c = self.queue[qi]
            run_of.setdefault(c, ri)
            while qi < len(self.queue) and self.queue[qi] == c:
                qi += 1
            ri += 1
        blocking = [0] * len(self.spots)
        blocks_front = [False] * len(self.spots)
        blocks_parked = [False] * len(self.spots)
        for i, bs in enumerate(bsets):
            if not self.spots[i].stack:
                continue
            for j in bs:
                blocking[j] += 1
                if cur[i] >= 0 and cur[i] == front:
                    blocks_front[j] = True
                if cur[i] >= 0 and cur[i] in parked:
                    blocks_parked[j] = True
        for i, s in enumerate(self.spots[:MAX_SPOTS]):
            if not s.stack:
                continue
            color, hidden, revealed = s.stack[0]
            k = i * SPOT_F
            out[k] = 1.0
            out[k + 1], out[k + 2] = s.x / wm, s.y / hm
            out[k + 3 + s.dir] = 1.0
            out[k + 7] = s.len / 4.0
            if not hidden or revealed:
                out[k + 8 + color] = 1.0
            else:
                out[k + 8 + MAX_COLORS] = 1.0  # unknown color
            out[k + 9 + MAX_COLORS] = 1.0 if blk[i] == 0 else 0.0   # is the path clear?
            out[k + 10 + MAX_COLORS] = 1.0 if s.garage else 0.0
            out[k + 11 + MAX_COLORS] = (len(s.stack) - 1) / 4.0
            if not hidden or revealed:
                # 12: this car's color equals the color of the next passenger in the queue
                out[k + 12 + MAX_COLORS] = 1.0 if color == front else 0.0
                # 13: a not-yet-full car of this color is already parked
                out[k + 13 + MAX_COLORS] = 1.0 if color in parked else 0.0
                if color in run_of:  # 1.0 = this color is the next run in the queue, lower = later
                    out[k + 14 + MAX_COLORS] = 1.0 - run_of[color] / QUEUE_RUNS
            out[k + 15 + MAX_COLORS] = len(bsets[i]) / 4.0       # how many cars block this one
            out[k + 16 + MAX_COLORS] = blocking[i] / 4.0         # how many cars this one blocks
            out[k + 17 + MAX_COLORS] = 1.0 if blocks_front[i] else 0.0   # blocks a car of the color needed NOW
            out[k + 18 + MAX_COLORS] = 1.0 if blocks_parked[i] else 0.0  # blocks a car whose color is already parked
        base = MAX_SPOTS * SPOT_F
        for j in range(MAX_SLOTS):
            k = base + j * SLOT_F
            if j >= len(self.slots):
                out[k + SLOT_F - 1] = 1.0  # locked slot
            elif self.slots[j]:
                c, cap, boarded = self.slots[j]
                out[k] = 1.0
                out[k + 1 + c] = 1.0
                out[k + 1 + MAX_COLORS] = boarded / cap
        base += MAX_SLOTS * SLOT_F
        run, i, q = 0, self.qhead, self.queue
        while i < len(q) and run < QUEUE_RUNS:
            c, n = q[i], 0
            while i < len(q) and q[i] == c:
                n += 1
                i += 1
            k = base + run * RUN_F
            out[k + c] = 1.0
            out[k + MAX_COLORS] = min(n / 10.0, 2.0)
            run += 1
        base += QUEUE_RUNS * RUN_F
        total = max(len(q), 1)
        for c in q[self.qhead:]:
            out[base + c] += 1.0 / total
        base += MAX_COLORS
        out[base] = (len(q) - self.qhead) / total
        out[base + 1] = sum(s is None for s in self.slots) / len(self.slots)
        out[base + 2] = self.cars_left() / max(self.total_cars, 1)
        return out

    def cars_left(self):
        return sum(len(s.stack) for s in self.spots)

    # ---------- ASCII rendering ----------
    def render(self):
        w, h = self.w, self.h
        grid = [[".", " "] for _ in range(w * h)]
        for s in self.spots:
            if not s.stack:
                continue
            color, hidden, revealed = s.stack[0]
            ch = LETTERS[color] if (not hidden or revealed) else "?"
            for k, (cx, cy) in enumerate(s.cells):
                grid[cx + cy * w] = [ch, ARROWS[s.dir]] if k == 0 else [ch.lower(), "#" if s.garage else " "]
        rows = ["".join("".join(c) for c in grid[y * w:(y + 1) * w]) for y in range(h)]
        slots = " ".join(f"[{LETTERS[p[0]]} {p[2]}/{p[1]}]" if p else "[ . ]" for p in self.slots)
        runs, i = [], self.qhead
        while i < len(self.queue):
            c, n = self.queue[i], 0
            while i < len(self.queue) and self.queue[i] == c:
                n += 1
                i += 1
            runs.append(f"{LETTERS[c]}x{n}")
        return "\n".join(rows) + f"\nslots: {slots}\nqueue: {' '.join(runs)}\n"