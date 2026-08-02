# Data access and preparation

This document separates the exact, bundled reproducibility inputs from the larger source collections. It is intentionally explicit about what is archived, what can be regenerated, and what is not asserted to be byte-identical.

## Included representative pair

[`data/representative-inputs/decimation-97674/`](data/representative-inputs/decimation-97674/) contains the two exact OBJ files used by the repository's representative Decimation case:

- `97674.obj`: the archived source input.
- `97674_decimation_50pct.obj`: the archived 50%-decimation target.

Use these files, rather than newly generated files, when running `scripts/reproduce_representative_table.ps1`. `MANIFEST.md` and `SHA256SUMS.txt` provide byte-level identities. The target is a historical artifact from the original data-preparation run; it was not regenerated for this repository update.

## Thingi10K source meshes

The original source models come from [Thingi10K](https://www.ten-thousand-models.appspot.com/). The collection exposes model metadata at:

```text
https://ten-thousand-models.appspot.com/api/v2/model/<file_id>
```

The metadata response contains the model-specific license, attribution information, and a `link` to the source mesh. For example, the bundled representative model can be inspected at [the official metadata endpoint for 97674](https://ten-thousand-models.appspot.com/api/v2/model/97674). Licenses are model-specific: consult the metadata before downloading, transforming, or redistributing any model.

For a portable single-model download, use:

```powershell
python .\scripts\data-preparation\get_thingi10k_model.py 97674 --output-dir .\external-data\thingi10k\97674
```

The downloader uses only the Python standard library, stores the raw mesh and the returned metadata JSON, and refuses to overwrite an existing download unless `--force` is passed. It replaces the historical downloader, which relied on a Thingiverse redirect plus Unix `wget` and is not suitable as a documented Windows workflow.

## OBJ normalization

The historical data directory used an OBJ-conversion/cleanup stage before solver runs. A portable preparation command is provided for that purpose:

```powershell
python -m pip install pymeshlab
python .\scripts\data-preparation\prepare_obj.py .\external-data\thingi10k\97674\97674.stl .\external-data\thingi10k\97674\97674.obj
```

`prepare_obj.py` imports the source mesh with PyMeshLab, removes unreferenced vertices, and writes an OBJ without normals, colors, or texture coordinates. It describes the historical cleanup operation but does **not** promise byte-identical OBJ output across PyMeshLab versions. Check the bundled checksum manifest when an exact archived input is required.

## 50% Decimation targets

The historic Decimation pipeline used Blender's `DECIMATE` modifier, a ratio of `0.5`, and `use_collapse_triangulate=True`. The equivalent parameterized Blender script is in [`scripts/data-preparation/blender_decimate.py`](scripts/data-preparation/blender_decimate.py):

```powershell
blender --background --python .\scripts\data-preparation\blender_decimate.py -- --input .\external-data\thingi10k\97674\97674.obj --output .\external-data\thingi10k\97674\97674_decimation_50pct.obj --ratio 0.5
```

This produces a same-class 50%-decimation target for new data preparation. Blender versions and exporters can reorder vertices/faces or alter serialization, so this command is not a claim that its output is byte-identical to the archived target. Use the shipped pair for checksum-verified representative reproduction.

## TetWild targets and the full corpus

The historical TetWild route paired a standardized Thingi10K OBJ `<id>.obj` with a pre-generated TetWild surface mesh `<id>_sf.obj`. The official [TetWild data page](https://wildmeshing.github.io/tetwild/) provides the 10k pre-generated tetmesh/surface-mesh collection and describes its research-use terms. Obtain that external archive directly from the official page, preserve its accompanying terms, and record the archive version/checksum in any new experiment.

The full corpus is deliberately not committed to this repository: it is large, models carry individual source licenses, and the historical experiment assets are not claimed to be a single globally version-pinned archive. The repository instead contains the raw historical CSV records plus the compact, license-attributed `97674` representative pair. The documented scripts in [scripts/data-preparation/](scripts/data-preparation/) can prepare new source/Decimation data without relying on hard-coded local paths.
