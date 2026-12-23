"""Measure the editable instrument and its motion. Does not save the scene."""

import bpy
import json
import math
from mathutils import Vector

s = bpy.context.scene
registry = s.objects
rig = registry["WINDWARD • FK"]
start = s.frame_current


def ensure(condition, message):
    if not condition:
        raise AssertionError(message)


def measure():
    s.frame_set(1)
    hub = registry["03 • Spindle"].matrix_world.translation
    centers = []
    for n in (1, 2, 3):
        cup = registry[f"05 • Cup {n}"]
        rim = registry[f"06 • Rim {n}"]
        arm = registry[f"04 • Spoke {n}"]
        for item in (cup, rim, arm):
            ensure(
                item.parent == rig
                and item.parent_type == "BONE"
                and item.parent_bone == "Wind",
                item.name,
            )
            ensure(not item.hide_render and not item.hide_get(), item.name)
        ensure(cup.type == "MESH" and len(cup.data.vertices) >= 150, cup.name)
        thickness = next((m for m in cup.modifiers if m.type == "SOLIDIFY"), None)
        ensure(
            thickness
            and thickness.show_render
            and abs(thickness.thickness - 0.0022) < 0.0001,
            cup.name,
        )
        ensure(any(m.type == "SUBSURF" for m in cup.modifiers), cup.name)
        ensure(rim.type == "CURVE" and rim.data.splines[0].use_cyclic_u, rim.name)
        pts = [rim.matrix_world @ p.co for p in rim.data.splines[0].bezier_points]
        center = sum(pts, Vector((0, 0, 0))) / len(pts)
        distances = [(v - center).length for v in pts]
        ensure(max(abs(d - 0.044) for d in distances) < 0.0005, rim.name)
        # Measure planar spacing around the shaft, whose top cap extends above the spokes.
        v = center - hub
        ensure(abs(v.z + 0.002) < 0.0005, rim.name)
        v.z = 0.0
        ensure(abs(v.length - 0.113) < 0.0005, rim.name)
        normal = (pts[0] - center).cross(pts[len(pts) // 4] - center).normalized()
        ensure(abs(v.normalized().dot(normal)) < 0.001, rim.name)
        ensure(abs(normal.z) < 0.001, rim.name)
        cage = [cup.matrix_world @ point.co for point in cup.data.vertices]
        ensure(max(abs((x - center).length - 0.044) for x in cage) < 0.0005, cup.name)
        tangent = Vector((0, 0, 1)).cross(v.normalized())
        depths = [(point - center).dot(tangent) for point in cage]
        ensure(
            abs(min(depths) + 0.044) < 0.0005 and abs(max(depths)) < 0.0005, cup.name
        )
        spokes = [arm.matrix_world @ point.co for point in arm.data.vertices]
        axis = v.normalized()
        projected = [(x - hub).dot(axis) for x in spokes]
        ensure(
            abs(min(projected)) < 0.0005 and abs(max(projected) - 0.113) < 0.0005,
            arm.name,
        )
        centers.append(v)
    angles = [math.degrees(centers[k].angle(centers[(k + 1) % 3])) for k in range(3)]
    ensure(max(abs(a - 120) for a in angles) < 0.05, "angular spacing")
    # Project relative to the chest to separate wind rotation from the torso animation.
    increments = []
    previous = None
    for frame in range(1, 98):
        s.frame_set(frame)
        parent = rig.pose.bones["Chest"]
        t = (
            parent.bone.matrix_local
            @ parent.matrix.inverted()
            @ rig.matrix_world.inverted()
        )
        delta = (
            t @ registry["06 • Rim 1"].matrix_world.translation
            - t @ registry["03 • Spindle"].matrix_world.translation
        )
        a = math.atan2(delta.y, delta.x)
        if previous is not None:
            increments.append(
                math.degrees(math.atan2(math.sin(a - previous), math.cos(a - previous)))
            )
        previous = a
    ensure(max(abs(x - 11.25) for x in increments) < 0.005, "nonuniform spin")
    result = dict(
        arms_mm=[round(v.length * 1000, 3) for v in centers],
        angles_deg=[round(a, 3) for a in angles],
        turns=round(sum(increments) / 360, 5),
        mean_deg_per_frame=round(sum(increments) / 96, 4),
        peak_step_error_deg=round(max(abs(x - 11.25) for x in increments), 6),
    )
    return result


try:
    print("STATION_REPORT=" + json.dumps(measure(), sort_keys=True))
finally:
    s.frame_set(start)
