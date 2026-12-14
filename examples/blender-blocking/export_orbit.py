"""Export world-space evidence and a seekable, independent browser copy. The Blender file stays intact."""

import json
import math
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as Block

bpy = import_module("bpy")
Vector = import_module("mathutils").Vector


def lens(camera: Block) -> dict[str, object]:
    focal = float(camera.data.lens)
    tangent = float(camera.data.sensor_width) / (2 * focal)
    return {
        "id": camera.name,
        "lens_mm": focal,
        "horizontal_fov_deg": math.degrees(2 * math.atan(tangent)),
        "vertical_fov_deg": math.degrees(2 * math.atan(tangent * 384 / 672)),
    }


def motion(scene: Block, folder: Path) -> None:
    names = ["courier", "manta.gold", "manta.coral"]
    marker = scene.get("courier_variant") == "standin"
    foot = [scene.objects["standin.body"]] if marker else [scene.objects[f"sole{s}"] for s in [-1, 1]]
    witness = scene.objects["camera.witness"]
    rows = []
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        camera = scene.camera
        mat = camera.matrix_world
        soles = [round(min((o.matrix_world @ v.co).z for v in o.data.vertices), 6) for o in foot]
        rows.append(
            {
                "frame": frame - scene.frame_start,
                "camera_id": camera.name,
                "world": {name: list(scene.objects[name].matrix_world.translation) for name in names},
                "camera_world": [list(row) for row in mat],
                "camera_direction": list(mat.to_quaternion() @ Vector((0, 0, -1))),
                "witness_world": [list(row) for row in witness.matrix_world],
                **({"base_z": soles[0]} if marker else {"sole_z": soles}),
            }
        )
    payload = {
        "fps": scene.render.fps,
        "size": [scene.render.resolution_x, scene.render.resolution_y],
        "units": "meters",
        "axis": "Blender Z up, world matrices row-major. GLB Y up uses (x, z, -y).",
        "markers": {m.name: m.frame - scene.frame_start for m in scene.timeline_markers},
        "samples": rows,
        "cameras": {"A": lens(scene.objects["camera.orbit"]), "B": lens(witness)},
        "camera_by_id": {o.name: lens(o) for o in scene.objects if o.type == "CAMERA"},
    }
    if marker:
        payload["courier_variant"] = "standin"
    (folder / "motion.json").write_text(json.dumps(payload, allow_nan=False) + "\n")


def export(folder: Path) -> None:
    scene = bpy.context.scene
    motion(scene, folder)
    scene.frame_set(1)
    bpy.ops.export_scene.gltf(
        filepath=str(folder / "guide.glb"),
        export_format="GLB",
        export_yup=True,
        export_cameras=True,
        export_lights=True,
        export_animations=True,
        export_frame_range=True,
        export_animation_mode="SCENE",
        export_anim_scene_split_object=False,
        export_anim_slide_to_zero=True,
        export_force_sampling=True,
        export_frame_step=1,
        export_optimize_animation_size=True,
    )


if __name__ == "__main__":
    export(Path(sys.argv[-1]).resolve())
