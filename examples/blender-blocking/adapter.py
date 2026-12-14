"""Trusted Blender entry point. All paths point inside a private job directory."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

bpy = import_module("bpy")
view = import_module("bpy_extras.object_utils").world_to_camera_view
Vector = import_module("mathutils").Vector


def validate(scene: SimpleNamespace, preset: str) -> None:
    if bpy.app.version != (4, 5, 17):
        raise ValueError("this pilot is pinned to Blender 4.5.17")
    if any(bpy.utils.blend_paths(packed=False)) or bpy.data.libraries:
        raise ValueError("external scene dependency: embed the texture or bake linked objects first")
    if (
        scene.use_nodes
        or (scene.sequence_editor and scene.sequence_editor.strips)
        or scene.render.use_freestyle
    ):
        raise ValueError("bake compositing, sequencing and Freestyle into standalone footage first")
    if bpy.data.texts or bpy.data.sounds or bpy.data.movieclips:
        raise ValueError("this pilot supports self-contained mesh and curve scenes only")
    for obj in scene.objects:
        if obj.type not in {"MESH", "CURVE", "EMPTY", "CAMERA", "LIGHT"} or obj.constraints or obj.modifiers:
            raise ValueError(f"unsupported rig on {obj.name}: bake its motion first")
        if obj.animation_data and (obj.animation_data.drivers or obj.animation_data.nla_tracks):
            raise ValueError(f"unsupported animation on {obj.name}: bake its motion first")
    expected = {"flat": "salt-flat", "orbit": "salt-flat-orbit", "minute": "salt-flat-minute"}[preset]
    if scene.get("id") != expected or not scene.camera:
        raise ValueError(f"select a {preset} scene and an active camera")
    total = 1440 if preset == "minute" else 360
    if (
        scene.frame_start != 1
        or scene.frame_end != total
        or scene.render.fps != 24
        or scene.render.fps_base != 1
    ):
        raise ValueError(f"expected Blender frames 1..{total} at 24 fps")
    if (
        scene.render.resolution_x != 672
        or scene.render.resolution_y != 384
        or scene.render.resolution_percentage != 100
    ):
        raise ValueError("expected a 672 x 384 guide")
    if preset != "flat":
        sparse = scene.get("courier_variant") == "standin"
        anchors = ["standin.body", "standin.head"] if sparse else ["sole-1", "sole1"]
        for name in [
            "courier",
            "manta.gold",
            "manta.coral",
            *anchors,
            "camera.orbit",
            "camera.witness",
        ]:
            if name not in scene.objects:
                raise ValueError(f"missing perspective anchor {name}")
        return
    if scene.camera.name != "camera.track":
        raise ValueError("select the Salt Flat tracking camera")
    for actor in ["courier", "jump", "splash", "manta.gold", "manta.coral", "pillar.occluder"]:
        if actor not in scene.objects:
            raise ValueError(f"missing object {actor}")
    for name in ["Boot sole", "Boot sole.001", "coat"]:
        if name not in scene.objects:
            raise ValueError(f"missing measurement anchor {name}")
    for marker in ["takeoff", "landing", "occluded", "visible"]:
        if marker not in scene.timeline_markers:
            raise ValueError(f"missing marker {marker}")


def encode_transforms(scene: SimpleNamespace) -> None:
    """Record real evaluated camera and foot positions for guide-vs-output review."""
    actors = {
        "courier": "coat",
        "manta.gold": "manta.gold",
        "manta.coral": "manta.coral",
        "pillar": "pillar.occluder",
    }
    feet = [scene.objects[k] for k in ["Boot sole", "Boot sole.001"]]
    points = []
    for index in range(360):
        scene.frame_set(1 + index)
        centers = {}
        for name, target in actors.items():
            obj = scene.objects[target]
            offset = {"courier": 0.18, "pillar": 2.35}.get(name, 0.0)
            uv = view(scene, scene.camera, obj.matrix_world @ Vector((0, 0, offset)))
            centers[name] = [round(uv.x, 6), round(1 - uv.y, 6)]
        foot_z = [round(min((o.matrix_world @ v.co).z for v in o.data.vertices), 6) for o in feet]
        points.append(
            {
                "frame": index,
                "centers": centers,
                "sole_z": foot_z,
                "camera_world": [list(row) for row in scene.camera.matrix_world],
            }
        )
    m = scene.camera.data
    result = {
        "blender": bpy.app.version_string,
        "engine": scene.render.engine,
        "device": scene.cycles.device,
        "scene": scene.get("id"),
        "camera": scene.camera.name,
        "projection": m.type,
        "ortho_width": m.ortho_scale,
        "units": "meters",
        "coordinates": "normalized top-left image origin, projected anchors, visibility not inferred",
        "anchors": actors,
        "fps": 24,
        "size": [672, 384],
        "start": scene.frame_start,
        "markers": {m.name: m.frame - scene.frame_start for m in scene.timeline_markers},
        "samples": points,
    }
    Path("motion.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    scene.frame_set(scene.frame_start)


def dispatch() -> None:
    op, preset, camera, a, b = sys.argv[sys.argv.index("--") + 1 :]
    scene = bpy.context.scene
    validate(scene, preset)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if op == "standin":
        import_module("standin").marker(scene)
        bpy.ops.wm.save_as_mainfile(filepath=str(Path("guide.blend").resolve()))
        return
    if op == "export":
        import_module("export_orbit").export(Path.cwd())
        return
    if op in {"plan", "revise"}:
        changes = import_module("revise").move_landing(scene, int(a))
        Path("changes.json").write_text(json.dumps(changes, indent=2) + "\n")
        if op == "revise":
            bpy.ops.wm.save_as_mainfile(filepath=str(Path("guide.blend").resolve()))
        return
    if op == "render":
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 4 if preset == "orbit" else 3
        scene.cycles.max_bounces = 1 if preset == "flat" else 0
        scene.cycles.use_denoising = False
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.filepath = str(Path("frames").resolve()) + "/"
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100
        scene.frame_step = 1
    if preset == "flat":
        encode_transforms(scene)
    else:
        if preset == "orbit":
            scene.camera = scene.objects["camera.witness" if camera == "B" else "camera.orbit"]
        import_module("export_orbit").motion(scene, Path.cwd())
    if op == "render":
        start, stop = int(a), int(b)
        if not (0 <= start < stop <= scene.frame_end):
            raise ValueError("invalid half-open interval")
        scene.frame_start, scene.frame_end = 1 + start, stop
        bpy.ops.render.render(animation=True)
    elif op != "inspect":
        raise ValueError(f"unknown operation {op}")


if __name__ == "__main__":
    dispatch()
