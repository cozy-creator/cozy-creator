"""Meters, Z up. Time dilates during the two leaps; integration uses physical seconds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import cos, hypot, pi, sin

RATE = 24
END = 1440
GRAVITY = 9.81
JUMPS = ((168, 252, 1.2), (936, 1020, 1.12))
CUTS = (0, 96, 390, 524, 614, 682, 777, 964, 1070, 1222, 1272, 1350)
BEATS = {
    "sprint": 0,
    "takeoff": 168,
    "apex": 210,
    "landing": 252,
    "pivot": 312,
    "sprint_west": 394,
    "duck": 483,
    "settle": 594,
    "kneel": 652,
    "signal": 776,
    "spring": 868,
    "second_takeoff": 936,
    "second_apex": 978,
    "second_landing": 1020,
    "turn": 1092,
    "gate": 1286,
    "look_up": 1354,
}
XYZ = tuple[float, float, float]


def unit(v: float) -> float:
    return max(0.0, min(1.0, v))


def ease(a: float, b: float, t: float) -> float:
    u = unit((t - a) / (b - a))
    return u * u * (3.0 - 2.0 * u)


def envelope(a: float, b: float, c: float, d: float, f: int) -> float:
    return ease(a, b, f) - ease(c, d, f)


def heading(f: int) -> float:
    return math.radians(
        -105 * ease(281, 355, f)
        - 95 * ease(373, 490, f)
        - 21 * ease(498, 566, f)
        - 51 * ease(660, 844, f)
        - 60 * ease(868, 929, f)
        - 36 * ease(1040, 1148, f)
        + 45 * ease(1246, 1334, f)
    )


def pace(f: int) -> float:
    # Ease through acceleration, braking and the planted landing recovery.
    return (
        3.6 * (1 - ease(252, 257, f))
        + 3.08 * envelope(325, 359, 546, 588, f)
        + 3.33 * envelope(852, 888, 1020, 1026, f)
        + 3.26 * envelope(1073, 1113, 1290, 1336, f)
    )


@dataclass(frozen=True)
class Mark:
    x: float
    y: float
    yaw: float
    arc: float
    phase: float
    speed: float
    seconds: float

    def world(self, dx: float, dy: float, z: float) -> XYZ:
        return (
            self.x + dx * cos(self.yaw) - dy * sin(self.yaw),
            self.y + dx * sin(self.yaw) + dy * cos(self.yaw),
            z,
        )

    def local(self, x: float, y: float, z: float) -> XYZ:
        dx, dy = x - self.x, y - self.y
        return dx * cos(self.yaw) + dy * sin(self.yaw), -dx * sin(self.yaw) + dy * cos(self.yaw), z


def trajectory() -> list[Mark]:
    x, y = -168 * 3.6 / RATE, 0.0
    seconds = 0.0
    marks = []
    for f in range(END):
        phase = arc = 0.0
        dt = 1.0 / RATE
        for takeoff, land, duration in JUMPS:
            if takeoff < f <= land:
                dt = duration / (land - takeoff)
                phase = (f - takeoff) / (land - takeoff)
                arc = 0.5 * GRAVITY * duration**2 * phase * (1 - phase)
        if f > 0:
            seconds += dt
            x += 0.5 * dt * (pace(f - 1) * cos(heading(f - 1)) + pace(f) * cos(heading(f)))
            y += 0.5 * dt * (pace(f - 1) * sin(heading(f - 1)) + pace(f) * sin(heading(f)))
        marks.append(Mark(x, y, heading(f), arc, phase, pace(f), seconds))
    return marks


def steps(marks: list[Mark], side: int) -> list[XYZ]:
    """World-space foot plants with a lifted swing between consecutive contacts."""
    windows = []
    for i, (a, b) in enumerate(((0, 168), (252, 936), (1020, END - 1))):
        start = a + 13 if i else a
        count = b - 8
        if a:
            windows.append(
                (a, a + 11, marks[a].world((0.18 if i == 1 else 0.205) - 0.067 * side, side * 0.122, 0))
            )
        last = a + 11 if i else -21
        center = start + 4 + (7 if side > 0 else 0)
        if not i:
            first = center - 15
            windows.append(
                (first - 2, first + 2, marks[0].world(first * 3.6 / RATE - 0.058 * side, side * 0.122, 0))
            )
            last = first + 2
        while center < count:
            m = marks[center]
            reach = 2 if m.speed > 2.4 else 4
            begin = max(center - reach, last + 2)
            stop = center + reach
            if stop < b - 5:
                windows.append((begin, stop, m.world(-0.058 * side, side * 0.122, 0)))
                last = stop
            center += 15
        if i < 2:
            windows.append((b - 3, b, marks[b].world(-0.174 - 0.048 * side, side * 0.122, 0)))
    result = []
    j = 0
    for f, m in enumerate(marks):
        while j + 1 < len(windows) and windows[j][1] < f:
            j += 1
        begin, stop, pos = windows[j]
        if f >= begin or j == 0:
            result.append(pos)
            continue
        _, last, p = windows[j - 1]
        t = (f - last) / (begin - last)
        u = ease(0, 1, t)
        if m.arc > 0:
            h = sin(pi * t)
            dx = (-0.174 - 0.048 * side) * (1 - u) + (0.21 - 0.067 * side) * u
            result.append(
                m.world(
                    dx + (0.46 if side < 0 else -0.43) * h,
                    side * (0.122 + 0.052 * h),
                    m.arc + (0.59 if side < 0 else 0.32) * h,
                )
            )
        else:
            distance = hypot(pos[0] - p[0], pos[1] - p[1])
            result.append(
                (
                    p[0] + (pos[0] - p[0]) * u,
                    p[1] + (pos[1] - p[1]) * u,
                    min(0.27, distance * 0.16) * sin(pi * t) ** 2,
                )
            )
    return result


def hip_height(f: int, m: Mark, feet: list[XYZ]) -> float:
    # Solve the highest reachable pelvis at this stride, then use a soft crouch
    # for landing, the low pass and the kneeling beat. Bones stay 47.3 cm long.
    low = envelope(451, 475, 493, 513, f) + envelope(605, 646, 682, 742, f)
    recovery = sum(envelope(b, b + 5, b + 8, b + 25, f) for a, b, d in JUMPS)
    push = sum(envelope(a - 11, a - 5, a - 4, a, f) for a, b, d in JUMPS)
    height = 0.877 + (0.031 * cos(4 * pi * f / 15) * min(1, m.speed / 3.3) if m.phase == 0 else 0)
    height -= 0.19 * push + 0.183 * recovery + 0.43 * low
    if m.arc > 0 or f in (168, 252, 936, 1020):
        return m.arc + 0.862
    for sign, (dx, dy, z) in zip((-1, 1), feet, strict=True):
        r = 0.946**2 - dx * dx - (dy - sign * 0.122) ** 2
        if r <= 0:
            raise ValueError(f"Foot overreach on {f}: {dx:.2f}, {dy:.2f}")
        height = min(height, 0.095 + z + math.sqrt(r) - 0.031)
    return height


# Sparse keys in absolute world coordinates. The wider approach, crossing,
# counter-orbits and exit are separate curves; no actor clip is looped.
GOLD = [
    (0, -22.5, 4.5, 2.7),
    (48, -16.3, 3.8, 2.56),
    (93, -10.2, 3.72, 2.3),
    (144, -1.37, 3.06, 2.18),
    (177, 3.51, 2.42, 2.06),
    (213, 4.99, 2.53, 2.42),
    (248, 5.56, 3.09, 2.47),
    (282, 5.86, 4.12, 2.17),
    (332, 8.82, 2.2, 2.36),
    (386, 7.17, -5.41, 2.96),
    (420, 3.72, -10.25, 3.42),
    (479, -5.7, -13.7, 3.52),
    (522, -11.6, -11.12, 2.84),
    (567, -17.8, -8.93, 2.47),
    (605, -20.1, -5.43, 2.18),
    (650, -16.7, -1.25, 2.77),
    (686, -12.72, -4.18, 3.29),
    (729, -15.44, -8.16, 3.57),
    (778, -19.4, -5.26, 2.74),
    (818, -16.8, -1.5, 2.35),
    (861, -13.2, -3.23, 2.28),
    (910, -10, -1.5, 2.08),
    (942, -8.4, 0.32, 1.49),
    (978, -8.94, 0.4, 1.31),
    (1016, -12.02, 1.0, 2.43),
    (1058, -13.67, 4.03, 3.51),
    (1110, -8.25, 7.79, 2.82),
    (1156, 0.64, 7.12, 2.99),
    (1190, 6.84, 6.79, 3.32),
    (1240, 14.63, 5.3, 4.89),
    (1295, 20.3, 6.14, 7.81),
    (1348, 24.03, 5.98, 5.46),
    (1384, 25.63, 2.3, 7.56),
    (1439, 30.94, 4.82, 11.4),
]
CORAL = [
    (0, -19.7, -0.26, 2.36),
    (48, -12.34, -0.2, 2.52),
    (92, -5.15, -0.55, 2.16),
    (142, 2.77, -0.83, 2.02),
    (168, 3.66, -0.54, 1.75),
    (192, 2.86, -0.1, 1.12),
    (211, 1.28, 0.15, 0.98),
    (252, 0.15, 0.37, 1.94),
    (284, -0.49, 0.14, 2.04),
    (341, 0.79, -3.81, 2.54),
    (388, 1.32, -7.78, 2.14),
    (428, -3.49, -7.07, 2.38),
    (458, -7.03, -7.93, 2.01),
    (481, -6.10, -10.12, 1.8),
    (507, -6.3, -13.24, 2.52),
    (553, -13.95, -14.34, 2.92),
    (607, -18.32, -9.95, 2.76),
    (650, -14.47, -8.48, 2.42),
    (686, -19.04, -5.89, 3.1),
    (729, -16.32, -1.6, 2.84),
    (778, -12.34, -4.36, 2.25),
    (818, -15.4, -8.18, 1.96),
    (861, -19.25, -5.9, 2.4),
    (910, -17.23, 0.54, 3.04),
    (944, -13.22, 4.82, 2.03),
    (981, -9.88, 5.69, 1.43),
    (1014, -5.63, 7.49, 1.84),
    (1056, -2.39, 6.91, 2.92),
    (1110, -1.44, 2.19, 3.55),
    (1156, 2.1, 0.03, 2.54),
    (1194, 7.05, -0.69, 2.16),
    (1240, 12.44, -1.03, 3.2),
    (1295, 20.2, -2.41, 4.33),
    (1348, 27.81, -1.08, 3.43),
    (1384, 26.17, 6.64, 4.19),
    (1439, 27.2, 12.25, 9.88),
]


def spline(keys: list[tuple[int, float, float, float]], frame: int) -> XYZ:
    i = next(i for i in range(len(keys) - 1) if keys[i + 1][0] >= frame)
    p, a, b, n = keys[max(0, i - 1)], keys[i], keys[i + 1], keys[min(i + 2, len(keys) - 1)]
    step = b[0] - a[0]
    t = (frame - a[0]) / step

    def at(j: int) -> float:
        v0 = (b[j] - p[j]) / (b[0] - p[0])
        v1 = (n[j] - a[j]) / (n[0] - a[0])
        return a[j] + (b[j] - a[j]) * t * t * (3 - 2 * t) + step * t * (1 - t) * (v0 * (1 - t) - v1 * t)

    return at(1), at(2), at(3)


# Post centers in meters. A gate marks the exit.
POSTS = [
    (-23.8, -3.1, 0.62, 4.5),
    (-23.5, 1.8, 0.65, 3.3),
    (-18.0, 7.42, 1.2, 6.95),
    (-11, 11, 1.1, 6.6),
    (-10.5, 13, 0.76, 5.35),
    (-5.55, -4.24, 0.75, 4.01),
    (-1.4, 10.8, 1.2, 6.5),
    (2.25, 10.5, 0.82, 5.6),
    (4.68, 10, 0.93, 4.38),
    (8.52, 10, 0.48, 3.6),
    (11.7, -4.8, 0.81, 4.0),
    (12.9, 9.2, 0.8, 6.4),
    (-3.8, -16.1, 0.94, 3.68),
    (-9, -17.63, 1, 5.22),
    (-22.66, -8.75, 0.72, 5.95),
    (-21.8, -10, 1.2, 5.55),
    (-15.3, 7.7, 1.75, 6.1),
    (-12.1, -18, 1.75, 5.1),
    (19, 8, 0.96, 5.6),
    (19, -5, 0.96, 5.6),
    (34, -6.7, 1.5, 5.7),
    (31, -5, 1.8, 7.3),
]
