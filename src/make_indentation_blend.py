"""Make the indentor experiment scene: squeeze.blend plus a spherical indentor.

Run with Blender itself (not blenderproc), from the repo root:

    ~/blender/blender-4.2.1-linux-x64/blender --background --python-exit-code 1 \
        --python src/make_indentation_blend.py -- [--radius 15] [--src ...] [--out ...]

Writes --out (default blender_files/v6/exp_setup/indentation.blend) and, next to
it, indentor.obj: the same sphere in mm, centred at its origin, in Blender's axes.
That OBJ is the indentor geometry for make_indentor_run.py and for perception.

The sphere stays hidden in renders; render_data.py shows it and moves it when a
run has an indentor_trajectory.csv. squeeze.blend itself is not changed.
"""
import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO = Path(__file__).resolve().parent.parent
EXP_SETUP = REPO / "blender_files" / "v6" / "exp_setup"

# Grey with the brightness of the yellow stage (linear luminance ~0.33); the real
# indentor is 3D-printed plastic, like the stage.
PLASTIC_GREY = (0.33, 0.33, 0.33, 1.0)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--radius", type=float, default=15.0, help="sphere radius in mm")
    parser.add_argument("--src", type=Path, default=EXP_SETUP / "squeeze.blend")
    parser.add_argument("--out", type=Path, default=EXP_SETUP / "indentation.blend")
    return parser.parse_args(argv)


def add_indentor(radius):
    if "Indentor" in bpy.data.objects:
        raise RuntimeError("the source scene already has an object named 'Indentor'")

    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius,
                                         location=(0.0, 0.0, 0.0))
    sphere = bpy.context.active_object
    sphere.name = sphere.data.name = "Indentor"
    bpy.ops.object.shade_smooth()

    # The yellow stage's material is plain plastic (Principled BSDF, roughness 0.5).
    material = bpy.data.materials["Material"].copy()
    material.name = "IndentorPlastic"
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = PLASTIC_GREY
    sphere.data.materials.append(material)
    return sphere


def main():
    args = parse_args()
    bpy.ops.wm.open_mainfile(filepath=str(args.src))
    sphere = add_indentor(args.radius)

    # Export while the sphere sits at the origin, so the OBJ is in its own frame.
    bpy.ops.object.select_all(action="DESELECT")
    sphere.select_set(True)
    # Triangulated: Open3D's OBJ reader silently drops quads and their vertices.
    bpy.ops.wm.obj_export(filepath=str(args.out.with_name("indentor.obj")),
                          export_selected_objects=True, forward_axis="Y", up_axis="Z",
                          export_materials=False, export_uv=False, export_triangulated_mesh=True)

    # Park it above the specimen (40 mm high) so it is easy to find in the UI.
    specimen = bpy.data.objects["SpecimenAxes"].location
    sphere.location = specimen + Vector((0.0, 0.0, 40.0 + args.radius + 5.0))
    sphere.hide_render = True

    # Saved beside squeeze.blend, so its relative texture paths stay valid; no
    # .blend1 backup when re-made (this session only, preferences are not saved).
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out))
    print(f"Wrote {args.out} and {args.out.with_name('indentor.obj')}")


if __name__ == "__main__":
    main()
