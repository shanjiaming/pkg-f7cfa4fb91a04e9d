"""Negative controls in an unsaved copy held in memory. Run in a fresh background process."""

from pathlib import Path
import runpy
import bpy

checker = runpy.run_path(str(Path(__file__).with_name("station.py")))["measure"]
objs = bpy.context.scene.objects


def check_change(label, obj, attr, replacement):
    previous = getattr(obj, attr)
    if attr == "scale":
        previous = tuple(previous)
    if attr == "parent_bone":
        inverse = obj.matrix_parent_inverse.copy()
        basis = obj.matrix_basis.copy()
    try:
        setattr(obj, attr, replacement)
        try:
            checker()
        except AssertionError as exc:
            print("DETECTED", label, str(exc))
        else:
            raise RuntimeError("fault not detected: " + label)
    finally:
        setattr(obj, attr, previous)
        if attr == "parent_bone":
            obj.matrix_parent_inverse = inverse
            obj.matrix_basis = basis
        bpy.context.view_layer.update()


check_change("hidden-cup", objs["05 • Cup 2"], "hide_render", True)
check_change("flattened-rim", objs["06 • Rim 3"], "scale", (1.0, 1.0, 0.7))
check_change("wrong-parent", objs["04 • Spoke 1"], "parent_bone", "Chest")
shell = next(m for m in objs["05 • Cup 1"].modifiers if m.type == "SOLIDIFY")
check_change("wrong-wall", shell, "thickness", 0.006)
act = objs["WINDWARD • FK"].animation_data.action
channel = next(
    f
    for layer in act.layers
    for strip in layer.strips
    for bag in strip.channelbags
    for f in bag.fcurves
    if '["Wind"]' in f.data_path
)
check_change("stationary-cups", channel, "mute", True)
print("RESTORED", checker()["turns"])
