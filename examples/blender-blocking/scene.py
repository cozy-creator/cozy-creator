"""Tideglass reference pilot. Generate editable Blender objects and ordinary keyframes."""

import json
import math
import sys
from importlib import import_module
from math import atan2, cos, pi, sin
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict

# Blender exposes its own dynamic RNA data blocks in its embedded Python.
bpy = import_module("bpy")
Block = SimpleNamespace
Vec = tuple[float, float, float]


class Camera(TypedDict):
    id: str
    start_x: float
    end_x: float
    width_m: float


class Shot(TypedDict):
    id: str
    brief: str
    fps: int
    frames: int
    size: list[int]
    scene_start: int
    takeoff: int
    landing: int
    camera: Camera
    occlusion: list[int]
    actors: list[str]
    units: str


TAU = 2 * pi
S = bpy.context.scene
M: dict[str, Block] = {}
SHOTS: Shot


def color(hex_code: str) -> tuple[float, ...]:
    def linear(byte: str) -> float:
        x = int(byte, 16) / 255
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    return tuple(linear(hex_code[i : i + 2]) for i in (0, 2, 4)) + (1,)


def material(name: str, hex_code: str, shade: bool = True) -> None:
    m = bpy.data.materials.new(name)
    m.diffuse_color = color(hex_code)
    m.use_nodes = True
    ns, link = m.node_tree.nodes, m.node_tree.links.new
    ns.clear()
    out = ns.new("ShaderNodeOutputMaterial")
    em = ns.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color(hex_code)
    link(em.outputs[0], out.inputs[0])
    if shade:
        # A directional key and a soft fill, evaluated from mesh normals.
        geometry = ns.new("ShaderNodeNewGeometry")
        dot = ns.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        dot.inputs[1].default_value = (0.55, -0.52, 0.66)
        link(geometry.outputs["Normal"], dot.inputs[0])
        ramp = ns.new("ShaderNodeMapRange")
        ramp.inputs["From Min"].default_value = -0.55
        ramp.inputs["To Min"].default_value = 0.29
        ramp.inputs["To Max"].default_value = 1.24
        link(dot.outputs["Value"], ramp.inputs[0])
        link(ramp.outputs[0], em.inputs["Strength"])
        for node, pos in [(geometry, -760), (dot, -550), (ramp, -340)]:
            node.location.x = pos
    out.location.x = 230
    M[name] = m


def put(
    name: str,
    data: Block | None = None,
    parent: Block | None = None,
    pos: Vec = (0, 0, 0),
    mat: str | None = None,
) -> Block:
    ob: Block = bpy.data.objects.new(name, data)
    S.collection.objects.link(ob)
    ob.parent = parent
    ob.location = pos
    if mat:
        ob.data.materials.append(M[mat])
    return ob


def mesh(
    name: str,
    verts: list[Vec],
    faces: list[tuple[int, ...]],
    mat: str,
    parent: Block | None = None,
    pos: Vec = (0, 0, 0),
) -> Block:
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    return put(name, data, parent, pos, mat)


def rings(
    name: str, rows: list[Vec], mat: str, parent: Block | None = None, pos: Vec = (0, 0, 0), n: int = 16
) -> Block:
    verts = [(rx * cos(TAU * i / n), ry * sin(TAU * i / n), z) for z, rx, ry in rows for i in range(n)]
    quads: list[tuple[int, ...]] = [
        (r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i)
        for r in range(len(rows) - 1)
        for i in range(n)
    ]
    quads.extend([tuple(reversed(range(n))), tuple(range(len(verts) - n, len(verts)))])
    return mesh(name, verts, quads, mat, parent, pos)


def ball(name: str, parent: Block, pos: Vec, radii: Vec, mat: str) -> Block:
    points = [pi * i / 10 for i in range(11)]
    return rings(
        name,
        [(-cos(t) * radii[2], max(0.001, sin(t)) * radii[0], max(0.001, sin(t)) * radii[1]) for t in points],
        mat,
        parent,
        pos,
    )


def arc(name: str, parent: Block, points: list[Vec], width: float, mat: str) -> Block:
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = width
    curve.bevel_resolution = 1
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for p, xyz in zip(spline.points, points):
        p.co = (*xyz, 1)
    return put(name, curve, parent, mat=mat)


def key(ob: Block, frame: int, **props: Vec) -> None:
    for path, value in props.items():
        setattr(ob, path, value)
        ob.keyframe_insert(data_path=path, frame=S.frame_start + frame)


def lerp(a: float, b: float, t: float) -> float:
    return a + t * (b - a)


def ramp(a: float, b: float, frame: float) -> float:
    u = max(0, min(1, (frame - a) / (b - a)))
    return u * u * (3 - 2 * u)


def cx(f: float) -> float:
    camera = SHOTS["camera"]
    return lerp(camera["start_x"], camera["end_x"], f / (SHOTS["frames"] - 1))


def backdrop() -> None:
    env = put("Sunset shallows")
    for name, hue in [
        ("sun", "ffdb8c"),
        ("lit", "fff1ac"),
        ("sky", "ffc692"),
        ("water", "147995"),
        ("skyline", "558795"),
        ("foam", "86faff"),
        ("peak", "2b596e"),
    ]:
        material(name, hue, False)
    mesh("Dusk", [(-35, 10, -1), (35, 10, -1), (35, 10, 10), (-35, 10, 10)], [(0, 1, 2, 3)], "sky", env)
    sky = M["sky"].node_tree
    coord = sky.nodes.new("ShaderNodeTexCoord")
    separate = sky.nodes.new("ShaderNodeSeparateXYZ")
    shade = sky.nodes.new("ShaderNodeValToRGB")
    coord.location.x, separate.location.x, shade.location.x = -820, -610, -360
    palette = shade.color_ramp
    palette.elements[0].color = color("fff7b3")
    palette.elements[1].color = color("052246")
    for at, hue in [(0.115, "fa957c"), (0.31, "2a96a6"), (0.62, "083458")]:
        palette.elements.new(at).color = color(hue)
    sky.links.new(coord.outputs["Generated"], separate.inputs[0])
    sky.links.new(separate.outputs["Z"], shade.inputs[0])
    sky.links.new(shade.outputs[0], sky.nodes.get("Emission").inputs["Color"])
    ball("Apricot sun", env, (1, 9.8, 0.62), (2.52, 0.04, 2.52), "sun")
    for i in range(34):
        x = -23 + i * 1.5 + 0.17 * sin(i)
        w = 0.12 + 0.2 * (0.5 + 0.5 * cos(7 * i))
        z = 0.18 + 1.45 * (0.5 + 0.5 * sin(i * 3.51)) ** 3
        if abs(x - 1) < 1.9:
            z *= 0.27
        rings(
            "Far basalt",
            [(0, w * 1.4, w), (z * 0.76, w * 0.64, w * 0.63), (z, 0.01, 0.02)],
            "skyline" if i % 2 else "peak",
            env,
            (x, 8 + 0.65 * sin(i * 4), 0),
            n=6,
        )
    # A real specular reflection of the animated scene, tinted toward the horizon.
    tree = M["water"].node_tree
    out = tree.nodes.get("Material Output")
    blend = tree.nodes.new("ShaderNodeMixShader")
    glass = tree.nodes.new("ShaderNodeBsdfAnisotropic")
    glass.inputs["Color"].default_value = color("aae8fd")
    glass.inputs["Roughness"].default_value = 0
    blend.inputs[0].default_value = 0.49
    tree.links.new(tree.nodes.get("Emission").outputs[0], blend.inputs[1])
    tree.links.new(glass.outputs[0], blend.inputs[2])
    tree.links.new(blend.outputs[0], out.inputs[0])
    mesh(
        "Reflecting pool",
        [(-40, -80, 0), (40, -80, 0), (40, 10, 0), (-40, 10, 0)],
        [(0, 1, 2, 3)],
        "water",
        env,
    )
    for i in range(300):
        x = (i * 7.852) % 35 - 17.5
        y = (i * 11.17) % 18 - 8.5
        width = 0.04 + 0.31 * (0.5 + 0.5 * sin(47 * i))
        ball("Water glint", env, (x, y, 0.001), (width, 0.027, 0.003), "sun" if abs(x - 1) < 2 else "skyline")
    p = rings(
        "pillar.occluder",
        [(0, 1.44, 1.33), (0.8, 1.26, 1.13), (4.44, 1.26, 1.1), (4.78, 0.89, 0.68), (5.1, 0.58, 0.32)],
        "slate",
        env,
        (cx(83.5) + 1.58, 2.46, 0),
        n=10,
    )
    for off in [-0.84, -0.4, 0.44, 0.69]:
        arc(
            "Basalt seam",
            p,
            [(off, -0.44, 4.85), (off, -0.94, 4.01), (0.77 * off, -1.12, 1.65), (0.88 * off, -1.35, 0.03)],
            0.022,
            "basalt",
        )
    for x in [-15, -13.6, 9.8, 13]:
        rings("Coast", [(0, 1, 0.7), (1.6, 0.62, 0.45), (3, 0.16, 0.09)], "basalt", env, (x, 6, 0), n=6)


def camera() -> None:
    cam = SHOTS["camera"]
    lens = bpy.data.cameras.new("Tracking lens")
    lens.type = "ORTHO"
    lens.ortho_scale = cam["width_m"]
    lens.lens = 50
    ob = put(cam["id"], lens)
    ob.rotation_euler.x = math.radians(78)
    S.camera = ob
    for f in [0, SHOTS["frames"] - 1]:
        key(ob, f, location=(cx(f), -25, 1.94 + 25 * math.tan(math.radians(12))))
    for curve in ob.animation_data.action.fcurves:
        for k in curve.keyframe_points:
            k.interpolation = "LINEAR"
    sun = bpy.data.lights.new("Low key", "SUN")
    sun.energy = 2.4
    light = put("Key light", sun)
    light.rotation_euler = (0.5, 0.78, 0)


def ray(name: str, second: bool) -> None:
    root = put(name)
    tip = "red" if second else "sun"
    body = "mint" if second else "lagoon"
    ball("Ray body", root, (0, 0, 0), (0.554, 0.32, 0.143), body)
    ball("Ivory belly", root, (0, 0, -0.056), (0.52, 0.305, 0.102), "ivory")
    for side in [-1, 1]:
        arc(
            "Horn",
            root,
            [(0.38, side * 0.16, 0.03), (0.57, side * 0.19, 0.065), (0.69, side * 0.13, 0.102)],
            0.037,
            tip,
        )
        ball("Eye", root, (0.31, side * 0.237, 0.04), (0.060, 0.05, 0.05), "navy")
        fin = put("Wing", parent=root)
        pts: list[Vec] = [
            (0.48, 0, 0),
            (0.29, side * 0.66, 0.03),
            (-0.012, side * 1.25, 0.103),
            (-0.29, side * 1.54, 0.18),
            (-0.18, side * 1.08, 0.12),
            (-0.45, side * 0.51, 0.02),
            (-0.56, 0, 0),
            (-0.08, side * 0.49, 0.085),
        ]
        faces: list[tuple[int, ...]] = [
            (i, (i + 1) % 7, 7) if side == 1 else (7, (i + 1) % 7, i) for i in range(7)
        ]
        mesh("Manta sail", pts, faces, body, fin)
        arc("Luminous edge", fin, pts[:4], 0.034, "ivory")
        arc("Wing tip", fin, pts[2:5], 0.066, tip)
        for index in range(4):
            y = 0.37 + 0.17 * index
            ball("Wing spot", fin, (0.145 - 0.069 * index, y * side, 0.086), (0.056, 0.063, 0.035), tip)
        for f in range(0, 369, 4):
            key(fin, f, rotation_euler=(side * (0.376 * sin(f / 9 + second * 2) - 0.044), 0, 0))
    arc(
        "Tail",
        root,
        [(-0.47, 0, 0), (-0.78, 0, 0.028), (-1.0, -0.06, 0.11), (-1.18, -0.14, 0.09)],
        0.028,
        tip,
    )
    for f in range(360):
        if second:
            # Travel toward the courier and skim the water below the jump.
            x = 3.94 - 6.82 * ramp(142, 263, f)
            z = 3.37 + 0.21 * cos(f * 0.064) - 2.42 * ramp(110, 195, f) + 2.28 * ramp(217, 281, f)
            key(
                root,
                f,
                location=(cx(f) + x, 0.59, z),
                rotation_euler=(-0.61 + 0.119 * cos(0.072 * f), 0.04 * cos(0.061 * f), pi),
            )
        else:
            # Width 1.87 m, center offset +0.245 m. A 2.52 m wide column
            # fully covers the silhouette through the marked crossing.
            x = cx(83.5) + 1.58 + 0.246 + 0.0245 * (f - 83.5)
            x += 1.86 * ramp(94, 116, f) + 4.97 * ramp(175, 340, f) - 1.9 * ramp(72, 48, f)
            if f < 72:
                x -= 0.068
            if f >= 96:
                x += 0.068
            z = 2.42 + 0.16 * sin(f * 0.082) + 0.39 * ramp(107, 165, f)
            key(root, f, location=(x, 4.75, z), rotation_euler=(0.62, 0.04 * sin(0.063 * f), 0))


def scarf(parent: Block) -> None:
    parts = []
    for i in range(18):
        s = i / 18
        trail = put("Silk joint", parent=parent, pos=(0 if i == 0 else -0.084, 0, 0))
        w = 0.074 - 0.025 * s
        mesh(
            "Saffron ribbon",
            [(0.01, -0.02, w), (-0.10, -0.02, w), (-0.10, -0.02, -w), (0.01, -0.02, -w)],
            [(0, 1, 2, 3)],
            "orange" if i != 15 else "sun",
            trail,
        )
        parts.append(trail)
        parent = trail
    for f in range(0, 365, 4):
        prior = 0.0
        for i, segment in enumerate(parts):
            angle = 0.61 * sin(0.18 * f - i * 0.43) - 0.15 + 0.12 * sin(0.09 * f - i * 0.15)
            key(segment, f, rotation_euler=(0, angle - prior, 0))
            prior = angle


def courier() -> None:
    root = put("courier")
    jump = put("jump", parent=root)
    torso = put("coat", parent=jump, pos=(0, 0, 0.91))
    rings(
        "Saffron coat",
        [(0, 0.197, 0.17), (0.13, 0.174, 0.156), (0.49, 0.23, 0.222), (0.60, 0.156, 0.166)],
        "yellow",
        torso,
    )
    rings("Belt", [(0.01, 0.2, 0.183), (0.084, 0.192, 0.18)], "navy", torso)
    ball("Collar", torso, (0, 0, 0.61), (0.209, 0.215, 0.109), "orange")
    scarf(put("Knot", parent=torso, pos=(-0.114, 0.033, 0.592)))
    ball("Face", torso, (0.036, 0, 0.827), (0.201, 0.195, 0.249), "skin")
    ball("Nose", torso, (0.23, 0, 0.82), (0.046, 0.067, 0.049), "skin")
    ball("Hair cap", torso, (-0.026, 0.008, 0.938), (0.247, 0.218, 0.216), "hair")
    ball("Bob", torso, (-0.132, 0, 0.807), (0.161, 0.215, 0.213), "hair")
    for s in [-1, 1]:
        for i in range(3):
            lock = ball(
                "Fringe",
                torso,
                (-0.136 + 0.092 * i, s * 0.165, 0.853 + 0.041 * i),
                (0.072, 0.067, 0.172),
                "hair",
            )
            lock.rotation_euler.y = 0.39
        ball("Eye", torso, (0.184, s * 0.112, 0.863), (0.024, 0.033, 0.049), "hair")
        ball("Glint", torso, (0.201, s * 0.131, 0.882), (0.010, 0.013, 0.013), "ivory")
        ball("Pin", torso, (0.010, s * 0.225, 0.926), (0.058, 0.014, 0.024), "sun")
        ball("Ear", torso, (0.005, s * 0.19, 0.791), (0.043, 0.043, 0.059), "skin")
        ball("Earring", torso, (0.005, s * 0.19, 0.715), (0.027, 0.029, 0.037), "mint")
    for f in range(0, 361, 2):
        key(root, f, location=(cx(f) - 3.39 + 6.29 * f / 359, 0, 0))
        airborne = ramp(155, 182, f) - ramp(242, 275, f)
        key(torso, f, rotation_euler=(0, 0.16 + 0.06 * abs(sin(f * 0.24)) - 0.105 * airborne, 0))
    for s in [-1, 1]:
        thigh = rings("Trousers", [(-0.487, 0.116, 0.114), (0, 0.148, 0.136)], "navy", jump)
        shin = rings("Calf", [(-0.48, 0.073, 0.071), (0, 0.112, 0.103)], "indigo", jump)
        boot = put("Boot", parent=jump)
        ball("Boot upper", boot, (0.036, 0, 0), (0.16, 0.094, 0.095), "hair")
        ball("Boot sole", boot, (0.043, 0, -0.065), (0.169, 0.098, 0.035), "orange")
        arm = rings(
            "Jacket sleeve",
            [(-0.353, 0.091, 0.092), (0, 0.125, 0.12)],
            "yellow",
            torso,
            (0, 0.225 * s, 0.478),
        )
        forearm = rings("Cuff", [(-0.291, 0.081, 0.077), (0, 0.099, 0.097)], "amber", arm, (0, 0, -0.33))
        ball("Glove", forearm, (0, 0, -0.319), (0.083, 0.09, 0.112), "navy")
        for f in range(0, 361, 2):
            gait = TAU * f / 22 + (pi if s < 0 else 0)
            run = 1 - ramp(155, 168, f) + ramp(266, 284, f)
            fly = ramp(168, 183, f) - ramp(233, 252, f)
            dx = 0.392 * cos(gait) * run + 0.36 * s * fly
            lift = max(0, -sin(gait)) * 0.31 * run + (0.12 if s < 0 else 0.40) * fly
            height = 0.81 - lift
            reach = math.hypot(dx, height)
            alpha = math.acos(min(1, reach / 0.96))
            theta = atan2(dx, height)
            ankle = (dx, 0.105 * s, 0.1 + lift)
            hip = (0, 0.105 * s, 0.91)
            knee = (0.48 * sin(theta + alpha), 0.105 * s, 0.91 - 0.48 * cos(theta + alpha))
            key(thigh, f, location=hip, rotation_euler=(0, -theta - alpha, 0))
            key(shin, f, location=knee, rotation_euler=(0, alpha - theta, 0))
            key(boot, f, location=ankle)
            key(arm, f, rotation_euler=(0, 0.84 * cos(gait) * run + 0.81 * s * fly + 0.1, 0))
            key(forearm, f, rotation_euler=(0, -1.22 + 0.36 * fly, 0))
    # Only the named vertical travel curve and the ring are retimed in revision two.
    for f in [0, *range(168, 253, 3), 359]:
        t = max(0, min(1, (f - 168) / 84))
        key(jump, f, location=(0, 0, 2.4 * 4 * t * (1 - t)))
    for k in jump.animation_data.action.fcurves[2].keyframe_points:
        k.interpolation = "LINEAR"
    rings_ob = put("splash", pos=(cx(252) - 3.39 + 6.29 * 252 / 359, 0, 0.012))
    for i in range(3):
        radius = 1.05 - i * 0.17
        arc(
            "Impact ring",
            rings_ob,
            [(radius * cos(TAU * k / 56), radius * sin(TAU * k / 56), 0) for k in range(57)],
            0.018,
            "foam",
        )
    for f, scale in [(251, 0), (252, 0.16), (258, 0.74), (268, 1.38), (280, 1.91), (281, 0)]:
        key(rings_ob, f, scale=(scale, scale, 1))
    for c in rings_ob.animation_data.action.fcurves:
        for k in c.keyframe_points:
            k.interpolation = "LINEAR"


def build() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    global S
    S = bpy.context.scene
    S.frame_start = SHOTS["scene_start"]
    S.frame_end = S.frame_start + SHOTS["frames"] - 1
    S.render.resolution_x, S.render.resolution_y = SHOTS["size"]
    S.render.resolution_percentage = 100
    S.render.fps = SHOTS["fps"]
    S.render.fps_base = 1
    S.unit_settings.system = "METRIC"
    S.view_settings.view_transform = "Standard"
    S.render.engine = "CYCLES"
    S.cycles.device = "CPU"
    S.cycles.samples = 3
    S.cycles.use_denoising = False
    S.cycles.use_adaptive_sampling = False
    S.cycles.max_bounces = 1
    S.cycles.diffuse_bounces = 0
    S.cycles.glossy_bounces = 1
    S.render.use_persistent_data = True
    S.render.image_settings.file_format = "PNG"
    S.render.image_settings.color_mode = "RGB"
    S.render.image_settings.compression = 12
    S.render.filepath = "//frames/"
    for name, hue in [
        ("hair", "201833"),
        ("navy", "192544"),
        ("indigo", "283a66"),
        ("yellow", "ffc032"),
        ("orange", "ff5715"),
        ("amber", "ef8515"),
        ("skin", "dc844e"),
        ("ivory", "fefbd7"),
        ("slate", "23314d"),
        ("basalt", "4c6282"),
        ("lagoon", "17c4dc"),
        ("mint", "45f3d4"),
        ("red", "f64940"),
    ]:
        material(name, hue)
    backdrop()
    camera()
    courier()
    ray("manta.gold", False)
    ray("manta.coral", True)
    occluded, visible = SHOTS["occlusion"]
    for name, frame in [
        ("occluded", occluded),
        ("visible", visible),
        ("takeoff", SHOTS["takeoff"]),
        ("landing", SHOTS["landing"]),
    ]:
        S.timeline_markers.new(name, frame=S.frame_start + frame)
    S.frame_set(S.frame_start)
    S["id"] = SHOTS["id"]
    S["brief"] = SHOTS["brief"]


if __name__ == "__main__":
    if bpy.app.version != (4, 5, 17):
        raise ValueError("expected Blender 4.5.17")
    spec, output = sys.argv[sys.argv.index("--") + 1 :]
    SHOTS = json.loads(Path(spec).read_text())
    # The analytic choreography below is designed for this exact timing.
    # Refuse a changed brief rather than moving a marker without moving its actor.
    if (
        SHOTS["id"],
        SHOTS["fps"],
        SHOTS["frames"],
        SHOTS["size"],
        SHOTS["scene_start"],
        SHOTS["occlusion"],
        SHOTS["takeoff"],
        SHOTS["landing"],
        SHOTS["units"],
        SHOTS["camera"]["id"],
        SHOTS["actors"],
    ) != (
        "salt-flat",
        24,
        360,
        [672, 384],
        1,
        [72, 96],
        168,
        252,
        "meters",
        "camera.track",
        ["courier", "manta.gold", "manta.coral"],
    ):
        raise ValueError("source and pilot shot contract disagree")
    build()
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(output).resolve()))
