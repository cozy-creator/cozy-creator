"""Retiming limited to the authored vertical motion, splash and contact marker."""

from types import SimpleNamespace


def move_landing(scene: SimpleNamespace, delta: int) -> dict[str, list[int] | list[str]]:
    offset = scene.frame_start
    current = scene.frame_current
    old = scene.timeline_markers["landing"].frame - offset
    takeoff = scene.timeline_markers["takeoff"].frame - offset
    new = old + delta
    if (takeoff, old, new) != (168, 252, 258):
        raise ValueError("expected the original blocking with takeoff at 168 and landing at 252")
    jump = scene.objects["jump"]
    if not jump.animation_data or not jump.animation_data.action:
        raise ValueError("missing jump action")
    height = jump.animation_data.action.fcurves.find("location", index=2)
    if not height or height.modifiers or any(key.interpolation != "LINEAR" for key in height.keyframe_points):
        raise ValueError("missing vertical curve on jump")
    for key in height.keyframe_points:
        t = key.co.x - offset
        if takeoff < t <= old:
            key.co.x = offset + takeoff + (t - takeoff) * (new - takeoff) / (old - takeoff)
    height.update()
    scene.timeline_markers["landing"].frame = new + offset
    splash = scene.objects["splash"]
    if not splash.animation_data or not splash.animation_data.action:
        raise ValueError("missing splash action")
    for curve in splash.animation_data.action.fcurves:
        if curve.data_path != "scale" or curve.modifiers:
            raise ValueError("unexpected edited splash channel, preserve it and revise by hand")
        for key in curve.keyframe_points:
            key.co.x += delta
        curve.update()
    # Preserve any artist offset between the ring and the original contact.
    courier = scene.objects["courier"]
    scene.frame_set(offset + old)
    before = courier.matrix_world.translation.copy()
    scene.frame_set(offset + new)
    after = courier.matrix_world.translation.copy()
    # Keep the collapsed ring at its old origin outside the changed interval.
    # Even a degenerate, zero-radius ring can contribute one sample on a ray.
    origin = splash.location.copy()
    for frame, position in [
        (offset, origin),
        (takeoff + 1 + offset, origin + after - before),
        (new + offset + 29, origin),
    ]:
        splash.location = position
        splash.keyframe_insert(data_path="location", frame=frame)
    for curve in splash.animation_data.action.fcurves:
        if curve.data_path == "location":
            for key in curve.keyframe_points:
                key.interpolation = "CONSTANT"
    scene.frame_set(current)
    return {
        "landing": [old, new],
        "affected": [takeoff + 1, max(old, new) + 29],
        "edited": ["jump.location.z", "landing", "splash.scale", "splash.location"],
    }
