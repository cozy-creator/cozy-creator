"""Salt Flat · perspective staging. All locators and camera poses are keyed in meters."""

from __future__ import annotations

import math
import sys
from importlib import import_module
from math import cos, pi, sin, sqrt
from pathlib import Path
from types import SimpleNamespace as Block

bpy = import_module("bpy")
Vector = import_module("mathutils").Vector
S = bpy.context.scene
Frame = tuple[float, float, float]
TAU = 2 * pi
cameras: dict[str, Block] = {}
palette: dict[str, Block] = {}
handles: dict[str, Block] = {}
FPS = 24
COUNT = 360
LIFT = 168
LAND = 252
SPEED = 3.6
SPAN = 1.20
DISTANCE = SPAN * SPEED


def sat(x: float) -> float:
    return min(1.0, max(0.0, x))


def ease(a: float, b: float, t: float) -> float:
    x = sat((t - a) / (b - a))
    return x * x * (3 - 2 * x)


def tint(hexcode: str) -> tuple[float, ...]:
    return tuple((int(hexcode[i : i + 2], 16) / 255) ** 2.2 for i in (0, 2, 4)) + (1,)


def matte(name: str, hexcode: str) -> None:
    m = bpy.data.materials.new(name)
    m.diffuse_color = tint(hexcode)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = m.diffuse_color
    bsdf.inputs["Emission Color"].default_value = m.diffuse_color
    bsdf.inputs["Emission Strength"].default_value = 0.29
    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.17
    palette[name] = m


def node(name: str, parent: Block | None = None, pos: Frame = (0, 0, 0), data: Block | None = None) -> Block:
    obj: Block = bpy.data.objects.new(name, data)
    S.collection.objects.link(obj)
    obj.parent = parent
    obj.location = pos
    handles[name] = obj
    return obj


def finish(name: str, parent: Block | None, c: Frame, m: str) -> Block:
    ob: Block = bpy.context.object
    ob.parent = parent
    ob.name = name
    ob.data.name = name
    ob.location = c
    ob.data.materials.append(palette[m])
    handles[name] = ob
    return ob


def oval(name: str, parent: Block | None, c: Frame, r: Frame, m: str) -> Block:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=1)
    ob = finish(name, parent, c, m)
    ob.scale = r
    for face in ob.data.polygons:
        face.use_smooth = True
    return ob


def block(name: str, parent: Block | None, c: Frame, size: Frame, m: str) -> Block:
    bpy.ops.mesh.primitive_cube_add(size=1)
    ob = finish(name, parent, c, m)
    ob.scale = size
    return ob


def cable(name: str, parent: Block, c: Frame, w: float, tip: float, m: str) -> Block:
    bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=w, radius2=tip, depth=1)
    ob = finish(name, parent, c, m)
    ob.rotation_mode = "QUATERNION"
    return ob


def segment(name: str, a: Frame, b: Frame, f: int) -> None:
    ob = handles[name]
    start, end = Vector(a), Vector(b)
    axis = end - start
    ob.location = (start + end) * 0.5
    quat = axis.to_track_quat("Z", "Y")
    if ob.rotation_quaternion.dot(quat) < 0:
        quat.negate()
    ob.rotation_quaternion = quat
    ob.scale = (1, 1, axis.length)
    for key in ("location", "rotation_quaternion", "scale"):
        ob.keyframe_insert(data_path=key, frame=f + 1)


def pose(name: str, f: int, xyz: Frame, rot: Frame = (0, 0, 0)) -> None:
    ob = handles[name]
    ob.location = xyz
    ob.rotation_euler = rot
    for key in ("location", "rotation_euler"):
        ob.keyframe_insert(data_path=key, frame=f + 1)


def build_runner() -> None:
    runner = node("courier")
    oval("pelvis", runner, (0, 0, 0), (0.138, 0.197, 0.123), "navy")
    spine = node("spine", runner)
    oval("ribcage", spine, (0, 0, 0.332), (0.138, 0.217, 0.246), "ochre")
    oval("waist", spine, (0, 0, 0.169), (0.125, 0.166, 0.171), "ochre")
    oval("neck", spine, (0, 0, 0.551), (0.073, 0.076, 0.116), "skin")
    face = node("head", spine, (0, 0, 0.715))
    oval("face", face, (0.032, 0, 0), (0.126, 0.107, 0.147), "skin")
    oval("nose", face, (0.15, 0, -0.019), (0.032, 0.029, 0.029), "skin")
    oval("bob", face, (-0.051, 0, 0.041), (0.135, 0.144, 0.154), "hair")
    oval("fringe", face, (0.049, 0, 0.108), (0.126, 0.119, 0.076), "hair")
    oval("scarf", spine, (0, 0, 0.529), (0.151, 0.155, 0.076), "orange")
    for i in range(11):
        cable(f"ribbon{i}", spine, (0, 0, 0), 0.051, 0.049, "orange")
    for s in (-1, 1):
        oval(f"eye{s}", face, (0.135, s * 0.054, 0.013), (0.016, 0.016, 0.017), "hair")
        oval(f"shoulder{s}", spine, (0, s * 0.191, 0.427), (0.107, 0.105, 0.104), "ochre")
        cable(f"sleeve{s}", spine, (0, 0, 0), 0.096, 0.068, "ochre")
        oval(f"elbow{s}", spine, (0, 0, 0), (0.069, 0.068, 0.071), "ochre")
        cable(f"forearm{s}", spine, (0, 0, 0), 0.068, 0.047, "ochre")
        oval(f"hand{s}", spine, (0, 0, 0), (0.066, 0.057, 0.082), "navy")
        cable(f"thigh{s}", runner, (0, 0, 0), 0.119, 0.095, "navy")
        oval(f"knee{s}", runner, (0, 0, 0), (0.096, 0.091, 0.092), "navy")
        cable(f"shin{s}", runner, (0, 0, 0), 0.086, 0.057, "blue")
        foot = node(f"ankle{s}", runner)
        oval(f"heel{s}", foot, (0.033, 0, 0.018), (0.115, 0.074, 0.089), "hair")
        oval(f"sole{s}", foot, (0.056, 0, -0.055), (0.151, 0.076, 0.04), "orange")


def path(f: int) -> tuple[float, float, float]:
    # The leap takes 1.2 physical seconds. Expand it to 84 presentation frames.
    u = sat((f - LIFT) / (LAND - LIFT))
    if f < LIFT:
        x = SPEED * (f - LIFT) / FPS
    elif f <= LAND:
        x = DISTANCE * u
    else:
        x = DISTANCE + 0.19 * ease(LAND, LAND + 10, f) + 0.46 * ease(268, 302, f)
    h = 4.905 * SPAN**2 * u * (1 - u)
    return x, h, u


def run(f: int) -> None:
    x, h, u = path(f)
    beat = f / FPS
    stride = 0.62
    gait = (f - LIFT) / (stride * FPS)
    airborne = sin(pi * u)
    running = 1 - ease(156, LIFT, f)
    braced = ease(156, 165, f) - ease(165, 175, f)
    compression = ease(LAND - 3, LAND + 5, f) - ease(LAND + 5, LAND + 19, f)
    recover = ease(268, 302, f)
    hip = (
        0.898 + 0.027 * cos(2 * TAU * gait) * running - 0.18 * braced - 0.204 * compression + 0.019 * recover
    )
    twist = sin(TAU * gait) * running * 0.20 + 0.12 * airborne
    lean = 0.091 + 0.215 * running + 0.33 * (compression + braced) + 0.13 * airborne
    pose("courier", f, (x, 0, h + hip))
    pose("spine", f, (0, 0, 0), (0, lean, twist))
    pose("head", f, (0, 0, 0.715), (0, -lean * 0.77, 0.11 * airborne))
    # Ribbon joints trail the shoulders. A narrow secondary oscillation
    # keeps the silhouette readable when seen from behind.
    a = (-0.106, 0.027, 0.535)
    for i in range(11):
        v = (i + 1) / 11
        omega = beat * 9.3 - v * 6.8
        b = (
            -0.106 - v * (0.43 + 0.41 * (running + 0.92 * airborne)),
            0.027 + v * (0.10 * sin(omega) + 0.13),
            0.535 + v * (0.14 * sin(omega * 0.87) - 0.21 - 0.34 * recover + 0.21 * airborne),
        )
        segment(f"ribbon{i}", a, b, f)
        a = b
    for s in [-1, 1]:
        cycle = (gait + (0 if s == -1 else 0.5)) % 1
        plant = 0.365
        reach = 0.5 * plant * stride * SPEED
        # Travel backward locally during stance at the exact forward speed.
        if cycle < plant:
            dx = reach - cycle * stride * SPEED
            lift = 0.0
        else:
            v = (cycle - plant) / (1 - plant)
            dx = -reach * cos(pi * v) - 0.138 * sin(TAU * v)
            lift = 0.335 * sin(pi * v) ** 2
        near = s == -1
        contact = 0.113 if near else -0.136
        dx = dx * running + contact * (1 - running) + (0.35 if near else -0.379) * airborne
        dx -= 0.19 * ease(LAND, LAND + 10, f)
        dx += 0.19 * ease(LAND + 10, LAND + 17, f)
        # One settling step after the initial crouch, then hold on both feet.
        step = ease(268 if near else 284, 287 if near else 302, f)
        dx += 0.46 * (step - recover)
        lift = lift * running + (0.59 if near else 0.355) * airborne + 0.13 * sin(pi * step)
        ankle = (dx, s * 0.126, 0.095 + lift - hip)
        socket = (0, s * 0.126, 0)
        length = math.hypot(dx, ankle[2])
        if length > 0.946:
            raise ValueError(f"unreachable stride at {f}, {length}")
        offset = sqrt(max(0, 0.473**2 - length**2 * 0.25))
        knee = (dx * 0.5 - offset * ankle[2] / length, s * 0.126, 0.5 * ankle[2] + offset * dx / length)
        segment(f"thigh{s}", socket, knee, f)
        pose(f"knee{s}", f, knee)
        segment(f"shin{s}", knee, ankle, f)
        pose(f"ankle{s}", f, ankle, (0, (0.23 if near else 0.63) * airborne, 0))
        shoulder = (0, s * 0.191, 0.427)
        upper = (-0.17 + 0.94 * sin(TAU * cycle)) * running - 0.78 * braced
        upper += (1.32 if not near else -1.21) * airborne + 0.44 * compression
        elbow = (0.316 * sin(upper), s * (0.23 + 0.18 * airborne), 0.427 - 0.316 * cos(upper))
        lower = upper + 0.22 + 1.25 * running + 0.92 * airborne + 0.58 * (braced + compression)
        hand = (elbow[0] + 0.309 * sin(lower), elbow[1] + s * 0.037, elbow[2] - 0.309 * cos(lower))
        segment(f"sleeve{s}", shoulder, elbow, f)
        segment(f"forearm{s}", elbow, hand, f)
        pose(f"elbow{s}", f, elbow)
        pose(f"hand{s}", f, hand, (0, -lower, 0))


def build_ray(name: str, tip: str) -> None:
    root = node(name)
    oval(name + ".keel", root, (0, 0, 0), (0.545, 0.362, 0.156), "teal")
    oval(name + ".belly", root, (0.016, 0, -0.052), (0.46, 0.347, 0.136), "ice")
    for s in [-1, 1]:
        horn = cable(name + f".horn{s}", root, (0.518, 0.15 * s, 0.027), 0.082, 0.025, tip)
        horn.rotation_mode = "XYZ"
        horn.rotation_euler.y = 1.8
        horn.scale.z = 0.46
        oval(name + f".eye{s}", root, (0.32, s * 0.265, 0.046), (0.052, 0.052, 0.052), "navy")
        verts = [
            (0.5, 0, 0),
            (0.34, s * 0.60, 0),
            (0.048, s * 1.24, 0.083),
            (-0.36, s * 1.70, 0.14),
            (-0.211, s * 1.05, 0.052),
            (-0.34, s * 0.66, 0),
            (-0.585, 0, 0),
            (-0.06, s * 0.58, 0.119),
            (-0.04, s * 0.55, -0.14),
        ]
        faces = [
            (i, (i + 1) % 7, c) if (c == 7) == (s == 1) else (c, (i + 1) % 7, i)
            for i in range(7)
            for c in (7, 8)
        ]
        data = bpy.data.meshes.new(name + ".fin")
        data.from_pydata(verts, [], faces)
        data.materials.append(palette["teal"])
        data.materials.append(palette[tip])
        data.materials.append(palette["ice"])
        for i, p in enumerate(data.polygons):
            p.material_index = 1 if i // 2 in (2, 3) else (2 if i % 2 else 0)
        node(name + f".fin{s}", root, data=data)
        for i in range(3):
            oval(
                name + f".spot{s}-{i}",
                root,
                (0.035 - 0.079 * i, s * (0.408 + 0.156 * i), 0.116),
                (0.052, 0.067, 0.027),
                tip,
            )
    for i in range(7):
        cable(name + f".tail{i}", root, (0, 0, 0), 0.037 - i * 0.003, 0.033 - i * 0.003, tip)


def swim(name: str, f: int) -> None:
    x, _, u = path(f)
    coral = name == "manta.coral"
    if coral:
        # The lower ray moves toward the courier and crosses underneath.
        p = ease(132, 267, f)
        xyz = (
            x + 5.35 - 9.86 * p,
            -0.22 + 0.62 * cos(f * 0.026),
            2.1 + 0.15 * sin(0.07 * f) - 1.27 * sin(pi * p) ** 2,
        )
        yaw = pi + 0.34 * cos(f * 0.023)
        roll = (-0.435 + 0.28 * sin(f * 0.037)) * (1 - 0.55 * sin(pi * p))
    else:
        xyz = (x + 1.86 + 1.11 * cos(f * 0.034), 3.33 + sin(f * 0.024), 2.3 + 0.253 * cos(f * 0.054))
        yaw = 0.08 + 0.35 * sin(f * 0.047)
        roll = 0.52 + 0.19 * cos(f * 0.051)
    pose(name, f, xyz, (roll, 0.09 * cos(0.084 * f), yaw))
    for s in [-1, 1]:
        pose(name + f".fin{s}", f, (0, 0, 0), (s * 0.308 * sin(f * 0.085 + 2 * coral), 0, 0))
    start = (-0.53, 0.0, 0.0)
    for i in range(7):
        a = (i + 1) / 7
        end = (-0.53 - 1.37 * a, 0.18 * a * sin(f * 0.114 - 4 * a), 0.198 * a * cos(f * 0.1 - a * 3))
        segment(name + f".tail{i}", start, end, f)
        start = end


def environment(posts: list[tuple[float, float, float, float]] | None = None) -> None:
    stage = node("stage")
    block("deck", stage, (-9, 0, -0.08), (130, 130, 0.16), "sand")
    for i in range(-32, 21 if posts is None else 37):
        block(f"line.x{i}", stage, (i, 0, 0.001), (0.012, 46, 0.002), "seam")
    for i in range(-21, 22):
        block(
            f"line.y{i}",
            stage,
            (-8 if posts is None else 0, i, 0.001),
            (58 if posts is None else 74, 0.012, 0.002),
            "seam",
        )
    pilot_posts = [
        (-24, -3, 0.73, 4.2),
        (-18, -3.4, 0.62, 3.9),
        (-13, 0.92, 0.88, 4.6),
        (-9, -2.55, 0.61, 3.45),
        (-5.85, -2.3, 0.48, 3.75),
        (-1.4, 3.39, 0.75, 4.8),
        (2.25, 6.1, 1.05, 6.4),
        (4.68, 4.8, 0.73, 3.38),
        (8.52, -1.85, 0.48, 3.6),
        (9.2, 1.35, 0.84, 4.0),
        (10.5, 6.2, 1.25, 5.3),
    ]
    for x, y, width, h in pilot_posts if posts is None else posts:
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=width * 0.5, depth=h)
        finish(f"pillar.{x}", stage, (x, y, h * 0.5), "slate")
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=width * 0.51, depth=0.094)
        finish(f"band.{x}", stage, (x, y, h * 0.23), "stone")
    for i in range(28):
        x = i * 3.02 - 44
        h = 1.34 + 2.32 * abs(sin(i * 2.8))
        block(
            f"distant{i}",
            stage,
            (x, (14 if posts is None else 25) + 4 * cos(i * 3.52), h * 0.5),
            (1.3, 2.1, h),
            "stone",
        )
    sky = bpy.data.worlds.new("Pale sky")
    sky.use_nodes = True
    sky.node_tree.nodes.get("Background").inputs[0].default_value = tint("bddced")
    sky.node_tree.nodes.get("Background").inputs[1].default_value = 0.78
    S.world = sky
    sky.cycles_visibility.diffuse = False
    key = bpy.data.lights.new("Key", "SUN")
    key.energy = 3.25
    key.angle = 0.19
    key.color = (1, 0.85, 0.64)
    ob = node("Key", data=key)
    ob.rotation_euler = (0.45, -0.48, 0.18)


def animate_camera(f: int) -> None:
    x, h, u = path(f)
    progress = ease(149, 282, f)
    # Azimuth sweeps 113 degrees through the leap. The camera descends to
    # a low angle under the apex, then rises to show both soles on landing.
    az = math.radians(-55 + 113 * progress - 6 * ease(278, 357, f))
    r = 4.96 + 2.26 * sin(pi * progress) + 0.85 * ease(276, 358, f)
    pos = (x + r * sin(az), -r * cos(az), 1.78 - 0.97 * sin(pi * progress) + 0.81 * ease(248, 292, f))
    target = (x + 0.39 - 0.43 * progress, 0, 1.16 + 0.64 * h)
    for cam, where, look in [
        ("camera.orbit", pos, target),
        ("camera.witness", (2.04, -10.64, 7.62), (2.03, 0, 1.24)),
    ]:
        obj = cameras[cam]
        obj.location = where
        angle = (Vector(look) - Vector(where)).to_track_quat("-Z", "Y")
        if obj.rotation_quaternion.dot(angle) < 0:
            angle.negate()
        obj.rotation_quaternion = angle
        obj.keyframe_insert(data_path="location", frame=f + 1)
        obj.keyframe_insert(data_path="rotation_quaternion", frame=f + 1)


def foundation(posts: list[tuple[float, float, float, float]] | None = None) -> None:
    global S
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene
    S.frame_start = 1
    S.frame_end = COUNT
    S.render.fps = FPS
    S.render.fps_base = 1
    S.render.resolution_x, S.render.resolution_y = 672, 384
    S.render.resolution_percentage = 100
    S.render.image_settings.file_format = "PNG"
    S.render.image_settings.color_mode = "RGB"
    S.render.image_settings.compression = 12
    S.render.filepath = "//frames/"
    S.render.engine = "CYCLES"
    S.cycles.device = "CPU"
    S.cycles.samples = 4
    S.cycles.max_bounces = 0
    S.cycles.use_denoising = False
    S.cycles.use_adaptive_sampling = False
    S.render.use_persistent_data = True
    S.unit_settings.system = "METRIC"
    S.view_settings.view_transform = "AgX"
    S.view_settings.look = "AgX - Medium High Contrast"
    S["id"] = "salt-flat-orbit"
    for name, hue in [
        ("navy", "182539"),
        ("blue", "364a61"),
        ("ochre", "f4a02f"),
        ("skin", "be7452"),
        ("hair", "192332"),
        ("orange", "ff520a"),
        ("teal", "079fa6"),
        ("ice", "ccfff8"),
        ("coral", "fb6754"),
        ("gold", "ffe186"),
        ("sand", "cac3ab"),
        ("seam", "98a499"),
        ("slate", "466078"),
        ("stone", "82969f"),
    ]:
        matte(name, hue)
    environment(posts)
    build_runner()
    build_ray("manta.gold", "gold")
    build_ray("manta.coral", "coral")
    for name, lens in [("camera.orbit", 33), ("camera.witness", 37)]:
        data = bpy.data.cameras.new(name)
        data.type = "PERSP"
        data.sensor_fit = "HORIZONTAL"
        data.sensor_width = 36.0
        data.lens = lens
        obj = node(name, data=data)
        obj.rotation_mode = "QUATERNION"
        cameras[name] = obj
    S.camera = cameras["camera.orbit"]


def build() -> None:
    foundation()
    for f in range(COUNT):
        run(f)
        swim("manta.gold", f)
        swim("manta.coral", f)
        animate_camera(f)
    for name, f in [("takeoff", LIFT), ("apex", 210), ("landing", LAND)]:
        S.timeline_markers.new(name, frame=f + 1)
    S.frame_set(157)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.shading.color_type = "MATERIAL"


if __name__ == "__main__":
    build()
    output = Path(sys.argv[-1]).resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
