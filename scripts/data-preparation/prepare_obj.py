"""Normalize a mesh to a geometry-only OBJ using the historic cleanup operation."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_mesh", type=Path, help="Source mesh accepted by PyMeshLab")
    parser.add_argument("output_obj", type=Path, help="Destination OBJ path")
    parser.add_argument("--force", action="store_true", help="Allow replacing an existing OBJ")
    args = parser.parse_args()

    if not args.input_mesh.is_file():
        raise FileNotFoundError(f"Input mesh does not exist: {args.input_mesh}")
    if args.output_obj.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite: {args.output_obj}. Re-run with --force to replace it.")

    try:
        import pymeshlab
    except ImportError as error:
        raise RuntimeError("PyMeshLab is required. Install it with: python -m pip install pymeshlab") from error

    args.output_obj.parent.mkdir(parents=True, exist_ok=True)
    mesh_set = pymeshlab.MeshSet()
    mesh_set.load_new_mesh(str(args.input_mesh))
    mesh_set.meshing_remove_unreferenced_vertices()
    mesh_set.save_current_mesh(
        str(args.output_obj),
        save_vertex_normal=False,
        save_wedge_texcoord=False,
        save_vertex_color=False,
        save_face_color=False,
    )
    print(f"Wrote {args.output_obj}")


if __name__ == "__main__":
    main()
