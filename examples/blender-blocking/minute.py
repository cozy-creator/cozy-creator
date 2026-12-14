"""One continuous set, a physical time map, and twelve independently editable camera shots."""

from __future__ import annotations

import sys
from math import atan2, cos, pi, radians, sin, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orbit as o
from choreography import (
    BEATS,
    CORAL,
    CUTS,
    END,
    GOLD,
    JUMPS,
    POSTS,
    XYZ,
    Mark,
    ease,
    envelope,
    hip_height,
    spline,
    steps,
    trajectory,
)

MARKS = trajectory()
FEET = {s: steps(MARKS, s) for s in (-1, 1)}
HEADINGS = {name: 0.0 for name in ("manta.gold", "manta.coral")}

# Unwrapped azimuth and radius in the XY plane, camera height, subject-relative
# aim height and focal length. The second camera preserves the uncut orbit.
CAMERA = {
    0: ("arrival", 29, (53, 8.7, 6.9, 1.1), (12, 5.9, 1.1, 1.16)),
    96: ("orbit", 33, (-55, 4.96, 1.78, 1.16), (58, 4.96, 1.78, 1.16)),
    390: ("crossing", 32, (-63, 6.2, 3.8, 1.3), (-164, 5.9, 0.68, 1.1)),
    524: ("brake", 32, (137, 5.8, 1.2, 1.15), (55, 4.82, 3.48, 1.17)),
    614: ("kneel", 43, (177, 5.3, 1.16, 1.07), (129, 4.83, 0.57, 0.99)),
    682: ("vortex", 25, (-25, 3.2, 13.4, 1.0), (45, 3.4, 12.3, 1.2)),
    777: ("signal", 30, (225, 6.15, 0.8, 1.7), (340, 7.1, 3.4, 1.32)),
    964: ("vault", 30, (-18, 6.2, 5.1, 1.38), (54, 5.96, 0.87, 1.14)),
    1070: ("return", 35, (-60, 6.24, 1.27, 1.05), (-7, 6.87, 2.92, 1.25)),
    1222: ("corridor", 28, (-69, 6.36, 2.01, 1.35), (-76, 7.3, 2.81, 1.37)),
    1272: ("threshold", 27, (46, 8.66, 3.14, 1.7), (39, 6.31, 0.97, 1.66)),
    1350: ("departure", 25, (-12, 8.75, 1.45, 2.52), (16, 18.83, 7.09, 5.43)),
}


def build_set() -> None:
    o.foundation(POSTS)
    o.S["id"] = "salt-flat-minute"
    o.S.frame_end = END
    o.S.cycles.samples = 3
    stage = o.handles["stage"]
    o.block("gate.lintel", stage, (19.0, 1.5, 5.83), (0.89, 14.65, 0.49), "slate")
    for x in [-21, -15, -9, -4, 2, 7, 12, 20, 25]:
        o.block(f"south.{x}", stage, (x, -22, 2.1), (1.4, 1.6, 4.2), "stone")
    for k in CUTS:
        short, focal, _, _ = CAMERA[k]
        name = f"camera.{short}"
        if name not in o.cameras:
            data = o.bpy.data.cameras.new(name)
            data.type = "PERSP"
            data.sensor_fit = "HORIZONTAL"
            data.sensor_width = 36.0
            data.lens = focal
            ob = o.node(name, data=data)
            ob.rotation_mode = "QUATERNION"
            o.cameras[name] = ob
        marker = o.S.timeline_markers.new(f"cut.{short}", frame=k + 1)
        marker.camera = o.cameras[name]
    for name, f in BEATS.items():
        if f not in CUTS:
            o.S.timeline_markers.new(name, frame=f + 1)
    o.S.camera = o.cameras["camera.arrival"]
    # The moving spots follow the root of the actual fin.
    for name in HEADINGS:
        for s in [-1, 1]:
            for j in range(3):
                o.handles[name + f".spot{s}-{j}"].parent = o.handles[name + f".fin{s}"]


def point_camera(name: str, where: XYZ, look: XYZ, f: int) -> None:
    obj = o.cameras[name]
    obj.location = where
    q = (o.Vector(look) - o.Vector(where)).to_track_quat("-Z", "Y")
    if obj.rotation_quaternion.dot(q) < 0:
        q.negate()
    obj.rotation_quaternion = q
    obj.keyframe_insert(data_path="location", frame=f + 1)
    obj.keyframe_insert(data_path="rotation_quaternion", frame=f + 1)


def cameras(f: int, m: Mark) -> None:
    if f == 0:
        point_camera("camera.witness", (2.04, -10.64, 7.62), (2.03, 0, 1.24), f)
    idx = max(i for i, k in enumerate(CUTS) if k <= f)
    first = CUTS[idx]
    end = CUTS[idx + 1] if idx + 1 < len(CUTS) else END
    short, _, a, b = CAMERA[first]
    u = ease(first, end - 1, f)
    az, dist, height, aim = [x + (y - x) * u for x, y in zip(a, b)]
    ahead = 0.28
    if first == 96:
        p = ease(149, 282, f)
        settle = ease(278, 389, f)
        az = -55 + 113 * p + 57 * settle
        dist = 4.96 + 2.26 * sin(pi * p) + 1.33 * settle
        height = 1.78 - 0.97 * sin(pi * p) + 1.75 * ease(248, 348, f)
        ahead = 0.39 - 0.43 * p
    if first == 614:
        aim -= 0.19 * envelope(605, 641, 679, 720, f)
    if first == 1350:
        ahead += u * 3.0
    az = radians(az)
    target = m.world(ahead, 0, aim + 0.64 * m.arc)
    where = (m.x + dist * sin(az), m.y - dist * cos(az), height)
    point_camera("camera." + short, where, target, f)


def courier(f: int, m: Mark) -> None:
    feet = [m.local(*FEET[s][f]) for s in [-1, 1]]
    h = hip_height(f, m, feet)
    fly = sin(pi * m.phase)
    gait = m.speed / 3.6 * (1 - fly)
    lean = 0.09 + 0.17 * gait + 0.1 * fly
    crouch = envelope(451, 474, 492, 512, f)
    kneel = envelope(605, 646, 682, 742, f)
    signal = envelope(697, 765, 796, 852, f)
    settle = sum(envelope(b, b + 5, b + 8, b + 25, f) for _, b, _ in JUMPS)
    push = sum(envelope(a - 11, a - 5, a - 4, a, f) for a, _, _ in JUMPS)
    look_up = ease(1302, 1354, f)
    lean += 0.65 * crouch + 0.24 * kneel + 0.32 * settle + 0.38 * push - 0.082 * look_up
    twist = 0.12 * (feet[0][0] - feet[1][0])
    o.pose("courier", f, (m.x, m.y, h), (0, 0, m.yaw))
    o.pose("spine", f, (0, 0, 0), (0, lean, twist))
    o.pose(
        "head",
        f,
        (0, 0, 0.715),
        (
            0,
            -lean * 0.78 - 0.27 * signal - 0.56 * look_up,
            0.43 * sin(f * 0.047) * (kneel + signal + look_up),
        ),
    )
    a = (-0.106, 0.027, 0.535)
    for i in range(11):
        v = (i + 1) / 11
        phase = m.seconds * 9.3 - v * 6.8
        b = (
            -0.106 - v * (0.46 + 0.41 * (gait + 0.95 * fly)),
            0.027 + v * (0.10 * sin(phase) + 0.13),
            0.535 + v * (0.14 * sin(phase * 0.87) - 0.21 - 0.23 * (1 - gait) + 0.28 * fly),
        )
        o.segment(f"ribbon{i}", a, b, f)
        a = b
    for s, (x, y, z) in zip((-1, 1), feet, strict=True):
        ankle = (x, y, z + 0.095 - h)
        hip = (0, s * 0.122, 0)
        # Analytic two-link IK. The forward bend vector is perpendicular
        # to the hip-ankle line, preserving both 47.3 cm bone lengths.
        line = o.Vector(ankle) - o.Vector(hip)
        bend = o.Vector((-line.z, 0, line.x)).normalized()
        if line.length > 0.946001:
            raise ValueError(f"leg reach {line.length} at {f}")
        k = o.Vector(hip) + line * 0.5 + bend * sqrt(max(0, 0.473**2 - line.length_squared * 0.25))
        knee = (k.x, k.y, k.z)
        o.segment(f"thigh{s}", hip, knee, f)
        o.pose(f"knee{s}", f, knee)
        o.segment(f"shin{s}", knee, ankle, f)
        o.pose(f"ankle{s}", f, ankle, (0, (0.23 if s < 0 else 0.63) * fly, 0))
        shoulder = (0, s * 0.191, 0.427)
        run_angle = -1.96 * (x + 0.058 * s) * gait
        arm = (
            run_angle
            - 0.69 * push
            + 1.03 * s * fly
            + 0.33 * settle
            - 0.89 * crouch
            + 0.51 * kneel
            + 2.43 * signal
        )
        spread = 0.10 + 0.42 * fly + 0.53 * signal + 0.31 * settle
        radius = 0.316 * cos(spread)
        elbow = (radius * sin(arm), s * (0.191 + 0.316 * sin(spread)), 0.427 - radius * cos(arm))
        lower = arm + 0.25 + 0.94 * gait + 0.85 * fly + 0.56 * (push + settle) + 0.77 * kneel - 0.39 * signal
        hand = (elbow[0] + 0.309 * sin(lower), elbow[1], elbow[2] - 0.309 * cos(lower))
        o.segment(f"sleeve{s}", shoulder, elbow, f)
        o.segment(f"forearm{s}", elbow, hand, f)
        o.pose(f"elbow{s}", f, elbow)
        o.pose(f"hand{s}", f, hand, (0, -lower, 0))


def manta(name: str, f: int, keys: list[tuple[int, float, float, float]]) -> None:
    pos = spline(keys, f)
    p, q = spline(keys, max(0, f - 2)), spline(keys, min(END - 1, f + 2))
    dx, dy, dz = [b - a for a, b in zip(p, q)]
    heading = atan2(dy, dx)
    prior = HEADINGS[name]
    heading += round((prior - heading) / (2 * pi)) * 2 * pi
    heading = prior + max(-0.128, min(0.128, heading - prior)) if f else heading
    HEADINGS[name] = heading
    coral = name == "manta.coral"
    seconds = MARKS[f].seconds
    phase = seconds * 2.26 + 2 * coral
    flip = -1 if coral else 1
    roll = flip * (0.41 + 0.23 * sin(phase * 0.48))
    safe = ease(0.9, 2.42, pos[2]) * (1 - 0.74 * envelope(456, 471, 491, 501, f))
    pitch = -0.27 * atan2(dz, (dx * dx + dy * dy) ** 0.5)
    o.pose(name, f, pos, (roll * safe, pitch, heading))
    for s in [-1, 1]:
        o.pose(name + f".fin{s}", f, (0, 0, 0), (s * (0.13 + 0.16 * safe) * sin(phase), 0, 0))
    start = (-0.53, 0.0, 0.0)
    for i in range(7):
        a = (i + 1) / 7
        end = (
            -0.53 - 1.37 * a,
            0.18 * a * sin(seconds * 2.74 - 4 * a),
            0.198 * a * cos(seconds * 2.4 - a * 3),
        )
        o.segment(name + f".tail{i}", start, end, f)
        start = end


def build() -> None:
    build_set()
    for f, m in enumerate(MARKS):
        courier(f, m)
        manta("manta.gold", f, GOLD)
        manta("manta.coral", f, CORAL)
        cameras(f, m)
        if not f % 120:
            print(f"Keyed {f} of {END}", flush=True)
    o.S.frame_set(1)
    o.S.camera = o.cameras["camera.arrival"]


if __name__ == "__main__":
    build()
    o.bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[-1]).resolve()))
