# Thingi10K 97674: archived 50% Decimation pair

## Files

| Role | File | Bytes | SHA-256 | Vertices | Faces |
| --- | --- | ---: | --- | ---: | ---: |
| Source A | `97674.obj` | 1,095,209 | `FCEC2C78394B422CCFA5E78586A991874F3982EBA3FE7C222D2D6C3F280511EE` | 10,984 | 22,080 |
| Target B | `97674_decimation_50pct.obj` | 375,258 | `6AAC6AA8B3017CAA0231BCCD65FF028282D0AF362CD3C835884CA81824DC6AD7` | 5,464 | 11,040 |

`SHA256SUMS.txt` is provided for direct checksum verification.

## Provenance

- Thingi10K file ID: `97674`
- Model name: `Big Ben`
- Source author: `MakeALot`
- Thingiverse Thing ID reported by Thingi10K: `33913`
- Metadata and current source link: <https://ten-thousand-models.appspot.com/api/v2/model/97674>
- Raw-source link reported by the metadata at the time of documentation: <https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/main/raw_meshes/97674.stl>

The source OBJ is the archived historical input (`Thingi10K_new/97674.obj` in the preparation workspace). It was byte-identical to that workspace's pre-cleaning OBJ copy. The target OBJ is the archived historical output (`Thingi10K_decimation/97674.obj`) from the 50%-Decimation route. The original preparation driver configured Blender with a ratio of `0.5` and `use_collapse_triangulate=True`.

This directory preserves those two exact artifacts for review. It does not claim that a new PyMeshLab or Blender run will serialize identical OBJ bytes; use [`../../../../scripts/reproduce_representative_table.ps1`](../../../../scripts/reproduce_representative_table.ps1) with the included files for the checksum-verified case.
