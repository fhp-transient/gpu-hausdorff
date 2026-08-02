"""Apply Blender's collapse Decimation modifier to one OBJ mesh.

Run through Blender and place these script arguments after ``--``:
blender --background --python blender_decimate.py -- --input source.obj --output target.obj --ratio 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy


def script_arguments() -> argparse.Namespace:
    if "--" not in sys.argv:
        raise SystemExit("Pass script arguments after '--'. Use --help after '--' for details.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="input_path", type=Path, required=True, help="Input OBJ")
    parser.add_argument("--output", dest="output_path", type=Path, required=True, help="Output OBJ")
    parser.add_argument("--ratio", type=float, default=0.5, help="DECIMATE ratio in (0, 1]; default: 0.5")
    parser.add_argument("--force", action="store_true", help="Allow replacing an existing output OBJ")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if not 0.0 < args.ratio <= 1.0:
        parser.error("--ratio must be greater than 0 and at most 1")
    return args


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def import_obj(path: Path) -> None:
    try:
        bpy.ops.wm.obj_import(filepath=str(path))
    except AttributeError:
        bpy.ops.import_scene.obj(filepath=str(path))


def export_obj(path: Path) -> None:
    try:
        bpy.ops.wm.obj_export(
            filepath=str(path),
            export_uv=False,
            export_normals=False,
            export_materials=False,
            export_object_groups=False,
            export_vertex_groups=False,
            export_smooth_groups=False,
            export_colors=False,
        )
    except AttributeError:
        bpy.ops.export_scene.obj(
            filepath=str(path),
            use_uvs=False,
            use_normals=False,
            use_materials=False,
            use_blen_objects=False,
            use_triangles=True,
        )


def main() -> None:
    args = script_arguments()
    if not args.input_path.is_file():
        raise FileNotFoundError(f"Input OBJ does not exist: {args.input_path}")
    if args.output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite: {args.output_path}. Re-run with --force to replace it.")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    clear_scene()
    import_obj(args.input_path)
    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if len(mesh_objects) != 1:
        raise RuntimeError(f"Expected one imported mesh object, found {len(mesh_objects)}.")

    mesh_object = mesh_objects[0]
    bpy.context.view_layer.objects.active = mesh_object
    mesh_object.select_set(True)
    modifier = mesh_object.modifiers.new(name="Decimate", type="DECIMATE")
    modifier.ratio = args.ratio
    modifier.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    export_obj(args.output_path)
    print(f"Wrote {args.output_path}")


if __name__ == "__main__":
    main()
