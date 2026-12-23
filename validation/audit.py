"""Read-only Blender scene checks. Invocation is documented in README.md."""

import bpy
import bmesh
from collections import Counter
import json
import numpy as np

scene = bpy.context.scene
objects = list(scene.objects)
rig = bpy.data.objects["WINDWARD • FK"]
start = scene.frame_current


def require(value, message):
    if not value:
        raise AssertionError(message)


def count(iterable):
    return sum(1 for _ in iterable)


def inspect_mesh(o):
    bm = bmesh.new()
    try:
        bm.from_mesh(o.data)
        edges = bm.edges
        return {
            "vertices": len(bm.verts),
            "polygons": len(bm.faces),
            "triangles": sum(len(f.verts) - 2 for f in bm.faces),
            "loose_edges": count(e for e in edges if e.is_wire),
            "loose_points": count(v for v in bm.verts if not v.link_edges),
            "multi_face_edges": count(e for e in edges if len(e.link_faces) > 2),
            "flipped_edge_pairs": count(
                e for e in edges if e.is_manifold and not e.is_contiguous
            ),
            "zero_area_faces": count(f for f in bm.faces if f.calc_area() == 0),
            "boundary_edges": count(e for e in edges if e.is_boundary),
        }
    finally:
        bm.free()


def check_skins():
    skins = {}
    deform = {b.name for b in rig.data.bones if b.use_deform}
    for o in objects:
        for mod in o.modifiers:
            if mod.type != "ARMATURE":
                continue
            require(
                mod.object == rig
                and mod.use_vertex_groups
                and not mod.use_bone_envelopes,
                o.name,
            )
            groups = {g.index for g in o.vertex_groups if g.name in deform}
            mixed = 0
            for point in o.data.vertices:
                weights = [
                    g.weight for g in point.groups if g.group in groups and g.weight > 0
                ]
                require(
                    weights and abs(sum(weights) - 1) < 1e-4,
                    (o.name, point.index, weights),
                )
                if len(weights) > 1:
                    mixed += 1
            skins[o.name] = [len(o.data.vertices), mixed]
    return skins


def evaluated(o, graph):
    m = o.evaluated_get(graph)
    d = m.to_mesh()
    try:
        coords = np.empty(3 * len(d.vertices), dtype=np.float32)
        d.vertices.foreach_get("co", coords)
        return coords.reshape((-1, 3)).astype(np.float64)
    finally:
        m.to_mesh_clear()


def points(sets, graph):
    mapped = []
    for o, coords in sets:
        matrix = np.array(o.evaluated_get(graph).matrix_world)
        mapped.append(coords @ matrix[:3, :3].T + matrix[:3, 3])
    return np.concatenate(mapped)


def accessible_geometry():
    require(not bpy.data.libraries and not bpy.data.texts, "Linked or embedded content")
    require(not bpy.utils.blend_paths(absolute=False), "External asset paths")
    require(
        not [i for i in bpy.data.images if i.source == "FILE" and i.filepath],
        "External image",
    )
    require(
        not any(o.type in {"MESH", "CURVE"} and not o.material_slots for o in objects),
        "Material slot missing",
    )
    totals = Counter()
    opening = {}
    for o in objects:
        if o.type != "MESH":
            continue
        values = inspect_mesh(o)
        totals.update(values)
        if values["boundary_edges"]:
            opening[o.name] = values["boundary_edges"]
    for group in (
        "loose_edges",
        "loose_points",
        "multi_face_edges",
        "flipped_edge_pairs",
        "zero_area_faces",
    ):
        require(totals[group] == 0, group)
    for label in opening:
        require(label.startswith(("04 • Lids", "05 • Cup", "Studio | sweep")), label)
        if not label.startswith("Studio"):
            require(
                any(m.type == "SOLIDIFY" for m in bpy.data.objects[label].modifiers),
                label,
            )
    return dict(totals), opening


def motion():
    graph = bpy.context.evaluated_depsgraph_get()
    scene.frame_set(1)

    def group(names):
        baked = []
        for o in objects:
            if (
                o.parent_bone in names
                and o.type in ("MESH", "CURVE")
                and not o.data.shape_keys
            ):
                baked.append((o, evaluated(o, graph)))
        require(baked, names)
        return baked

    # These groups are rigid pieces carried directly by the corresponding bones.
    head = group({"Head", "Tip"})
    rotor = group({"Wind"})
    hand = group({"Palm.L"})
    boots = group({"Boot.L", "Boot.R"})
    measurements = []
    first = None
    sleeve = bpy.data.objects["01 • Storm sleeve.L"]
    for frame in range(1, 98):
        scene.frame_set(frame)
        cranial = points(head, graph)
        cup = points(rotor, graph)
        waving = points(hand, graph)
        base = points(boots, graph)
        # A positive projected interval gap certifies a separating plane between the two sets.
        toward = np.mean(cranial, axis=0) - np.mean(cup, axis=0)
        toward[2] = 0
        toward /= np.linalg.norm(toward)
        shaft = float((cranial @ toward).min() - (cup @ toward).max())
        # The lowered hand lies below the head. Choose the strongest valid
        # separating plane among X, Z and the direction between the two clouds.
        axis = np.mean(waving, axis=0) - np.mean(cranial, axis=0)
        axis /= np.linalg.norm(axis)
        space = max(
            float(waving[:, 0].min() - cranial[:, 0].max()),
            float(cranial[:, 2].min() - waving[:, 2].max()),
            float((waving @ axis).min() - (cranial @ axis).max()),
        )
        left = rig.pose.bones["Palm.L"]
        measurements.append(
            (frame, shaft, space, float(base[:, 2].min()), float(left.head.z))
        )
        if frame == 1:
            first = [cranial, cup, waving, base, evaluated(sleeve, graph)]
        if frame == 97:
            end = [cranial, cup, waving, base, evaluated(sleeve, graph)]
            drift = max(
                float(np.linalg.norm(x - y, axis=1).max()) for x, y in zip(first, end)
            )
        if frame in (11, 64, 32):
            expected = 0 if frame == 32 else 1
            for s in (".L", ".R"):
                key = bpy.data.objects["04 • Lids" + s].data.shape_keys.key_blocks[
                    "Blink" + s
                ]
                require(abs(key.value - expected) < 1e-5, "unexpected eyelid pose")
    data = np.array(measurements)
    joints = [rig.pose.bones[k].name for k in ("Palm.L", "Wind", "Head", "Spine")]
    result = {
        "frame_count_with_loop": len(measurements),
        "control_sample": joints,
        "rotor_head_gap_mm": round(data[:, 1].min() * 1000, 4),
        "rotor_closest_frame": int(data[data[:, 1].argmin(), 0]),
        "left_hand_head_gap_mm": round(data[:, 2].min() * 1000, 4),
        "left_hand_closest_frame": int(data[data[:, 2].argmin(), 0]),
        "min_boot_z_mm": round(data[:, 3].min() * 1000, 6),
        "max_boot_z_mm": round(data[:, 3].max() * 1000, 6),
        "palm_min_max_z_mm": [
            round(data[:, 4].min() * 1000, 3),
            round(data[:, 4].max() * 1000, 3),
        ],
        "maximum_loop_difference_mm": round(drift * 1000, 6),
    }
    require(drift < 0.0001, result)
    require(max(abs(data[:, 3])) < 0.0001, result)
    require(np.ptp(data[:, 4]) > 0.39, result)
    require(data[:, 1].min() > 0 and data[:, 2].min() > 0, result)
    return result


def run():
    totals, openings = accessible_geometry()
    report = {
        "version": bpy.app.version_string,
        "counts": dict(Counter(o.type for o in objects)),
        "collections": len(scene.collection.children),
        "bones": len(rig.data.bones),
        "materials": len(
            {m.material.name for o in objects for m in o.material_slots if m.material}
        ),
        "custom_shapes": sorted(
            k.name for data in bpy.data.shape_keys for k in list(data.key_blocks)[1:]
        ),
        "source_cages": totals,
        "intentional_open_edges": openings,
        "skins_vertex_count_and_mixed": check_skins(),
        "motion": motion(),
    }
    print("RIDGE_REPORT=" + json.dumps(report, ensure_ascii=False, sort_keys=True))


try:
    run()
finally:
    scene.frame_set(start)
