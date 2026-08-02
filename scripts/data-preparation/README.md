# Data-preparation scripts

These scripts document a portable replacement for the historic data-preparation path. The older local scripts embedded drive letters, a fixed Blender executable, and Unix-only `wget`; they are not copied here as a promised turnkey workflow.

## 1. Download a Thingi10K model

```powershell
python .\scripts\data-preparation\get_thingi10k_model.py <file_id> --output-dir .\external-data\thingi10k\<file_id>
```

The script fetches the official metadata API, writes `<file_id>.metadata.json`, and downloads the model's advertised source mesh. Inspect the metadata's model-specific license before use.

## 2. Normalize it to OBJ

Install PyMeshLab and run:

```powershell
python -m pip install pymeshlab
python .\scripts\data-preparation\prepare_obj.py <input-mesh> <output.obj>
```

This loads the source mesh, removes unreferenced vertices, and writes a geometry-only OBJ. The script models the historic cleanup step; no byte-identical output is guaranteed across tool versions.

## 3. Generate a Decimation target

Run the script with Blender, placing script arguments after `--`:

```powershell
blender --background --python .\scripts\data-preparation\blender_decimate.py -- --input <input.obj> --output <target.obj> --ratio 0.5
```

It applies Blender's `DECIMATE` modifier and enables collapse triangulation. It is intended for preparing new data. For the included representative case, use the archived files in `data/representative-inputs/decimation-97674/` instead of expecting a regenerated target to have identical bytes.
