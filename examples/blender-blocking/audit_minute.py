"""Measure the evaluated Blender scene, independent of the generation functions.

This audit is for the original minute fixture. Human edits can legitimately
change its camera moves, timing, dimensions and silhouettes.
"""

import itertools
import json
import math
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as Block

bpy = import_module("bpy")
bvh = import_module("mathutils.bvhtree").BVHTree


def mesh_tree(root: Block) -> Block:
    # Every actor is a rigid hierarchy of actual closed or two-sided meshes.
    vertices: list[Block] = []
    faces: list[tuple[int, ...]] = []
    for obj in root.children_recursive:
        if obj.type != "MESH":
            continue
        start = len(vertices)
        transform = obj.matrix_world
        vertices.extend(transform @ v.co for v in obj.data.vertices)
        faces.extend(tuple(start + i for i in face.vertices) for face in obj.data.polygons)
    tree: Block = bvh.FromPolygons(vertices, faces)
    return tree


def require(ok: bool, why: str, frame: int) -> None:
    if not ok:
        raise ValueError(f"frame {frame}: {why}")


def measure(scene: Block) -> dict[str, object]:
    deps = bpy.context.evaluated_depsgraph_get()
    courier, coral, gold = (scene.objects[k] for k in ("courier", "manta.coral", "manta.gold"))
    previous: dict[int, Block] = {}
    displacement = 0.0
    bone_error = 0.0
    low = math.inf
    min_wing = math.inf
    pairs = 0
    for frame in range(1440):
        scene.frame_set(frame + 1)
        for s in [-1, 1]:
            for name in ("thigh", "shin"):
                bone_error = max(bone_error, abs(scene.objects[f"{name}{s}"].scale.z - 0.473))
            foot = scene.objects[f"sole{s}"]
            z = min((foot.matrix_world @ v.co).z for v in foot.data.vertices)
            low = min(low, z)
            if z < 1e-5:
                ankle = scene.objects[f"ankle{s}"].matrix_world.translation.copy()
                if s in previous:
                    displacement = max(displacement, (ankle - previous[s]).length)
                previous[s] = ankle
            else:
                previous.pop(s, None)
            for ray in (coral, gold):
                wing = scene.objects[f"{ray.name}.fin{s}"]
                min_wing = min(min_wing, min((wing.matrix_world @ v.co).z for v in wing.data.vertices))
        for first, last, duration in ((168, 252, 1.20), (936, 1020, 1.12)):
            if first <= frame <= last:
                u = (frame - first) / (last - first)
                height = 0.862 + 0.5 * 9.81 * duration**2 * u * (1 - u)
                require(
                    abs(courier.matrix_world.translation.z - height) < 1e-5, "pelvis left trajectory", frame
                )
                expected = 2 if frame in (first, last) else 0
                require(len(previous) == expected, "wrong sole contacts", frame)
        for a, b in itertools.combinations([courier, coral, gold], 2):
            # Conservative radii include the long trailing tails and scarf.
            if (a.matrix_world.translation - b.matrix_world.translation).length < 4.1:
                pairs += 1
                require(not mesh_tree(a).overlap(mesh_tree(b)), f"overlap: {a.name}, {b.name}", frame)
        origin = scene.camera.matrix_world.translation
        direction = courier.matrix_world.translation - origin
        hit, _, _, _, obj, _ = scene.ray_cast(deps, origin, direction.normalized(), distance=direction.length)
        require(not (hit and obj.name.startswith("pillar.")), "column hides pelvis", frame)
    require(displacement < 1e-4, "ankle skated while planted", 1439)
    require(bone_error < 1e-5, "leg segment stretched", 1439)
    require(low >= -1e-5 and min_wing > 0, "actor crossed deck", 1439)
    return {
        "frames": 1440,
        "sampled_mesh_pairs": pairs,
        "peak_planted_ankle_displacement_m": displacement,
        "largest_leg_length_error_m": bone_error,
        "lowest_sole_m": low,
        "lowest_fin_m": min_wing,
    }


if __name__ == "__main__":
    summary = measure(bpy.context.scene)
    with Path(sys.argv[-1]).open("x") as stream:
        print(json.dumps(summary, indent=2), file=stream)
    print(json.dumps(summary))
