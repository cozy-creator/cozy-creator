"""Replace only the courier's children on a trusted, previously authored perspective scene."""

from importlib import import_module
from types import SimpleNamespace as Block

bpy = import_module("bpy")


def marker(scene: Block) -> None:
    """Two meshes. Keep the original animated root and all non-courier objects."""
    if scene.get("id") not in {"salt-flat-orbit", "salt-flat-minute"}:
        raise ValueError("expected the perspective jump or minute")
    root = scene.objects["courier"]
    timing = {"takeoff": 168, "landing": 252}
    if scene.get("id") == "salt-flat-minute":
        timing.update(second_takeoff=936, second_landing=1020)
    if any(
        name not in scene.timeline_markers or scene.timeline_markers[name].frame != frame + scene.frame_start
        for name, frame in timing.items()
    ):
        raise ValueError("the original ground-contact markers are required")
    if root.parent or root.type != "EMPTY" or root.animation_data is None:
        raise ValueError("expected the authored courier root in world space")
    if "standin.body" in scene.objects:
        raise ValueError("this scene already contains the stand-in")
    # Child objects include the original limb, scarf and face animation.
    for child in list(root.children_recursive):
        bpy.data.objects.remove(child, do_unlink=True)
    bpy.ops.mesh.primitive_cone_add(vertices=28, radius1=0.167, radius2=0.245, depth=1)
    body = bpy.context.object
    body.name = "standin.body"
    body.data.name = body.name
    body.parent = root
    body.data.materials.append(bpy.data.materials["orange"])
    for polygon in body.data.polygons:
        polygon.use_smooth = len(polygon.vertices) == 4
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.204)
    head = bpy.context.object
    head.name = "standin.head"
    head.data.name = head.name
    head.parent = root
    # Offset along the original root's local +X axis to indicate facing.
    head.location = (0.111, 0, 0.643)
    head.data.materials.append(bpy.data.materials["hair"])
    for face in head.data.polygons:
        face.use_smooth = True
    initial = scene.frame_current
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        n = frame - scene.frame_start
        lift = 0.0
        for a, b, seconds in ((168, 252, 1.2), (936, 1020, 1.12)):
            if a < n < b:
                u = (n - a) / (b - a)
                lift = 0.5 * 9.81 * seconds**2 * u * (1 - u)
        # The top follows the pelvis plus a fixed offset. Keep the bottom
        # on the deck outside the two flights, including the low duck.
        bottom = lift - root.matrix_world.translation.z
        body.location = (0, 0, (bottom + 0.47) / 2)
        body.scale = (1, 1, 0.47 - bottom)
        body.keyframe_insert(data_path="location", index=2, frame=frame)
        body.keyframe_insert(data_path="scale", index=2, frame=frame)
    scene.frame_set(initial)
    scene["courier_variant"] = "standin"
