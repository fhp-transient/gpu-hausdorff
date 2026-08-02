# Historical Benchmark Records

## Status and scope

The CSV files in this directory were copied verbatim from an archived local experiment directory on 2026-08-01.  They are precomputed historical records; adding them to this repository did not build or run the CPU or CUDA solver.

They are useful for reviewing prior runtime and certification measurements, but they are not a replacement for the original input meshes or a claim that every aggregate exactly matches the final-paper revision.  In particular, filtering rules, GPU hardware, software configuration, and code revisions can change timing statistics and aggregate speedups.

## Inventory

| File | Rows | Contents |
| --- | ---: | --- |
| `3060/thinking10k_gpu_tetwild_1216_3060 (2).csv` | 9,835 | Raw GPU TetWild-boundary records on RTX 3060. |
| `3060/tk_gpu_obj_dec_1216_3060 (2).csv` | 9,966 | Raw GPU 50%-decimation records on RTX 3060. |
| `4070/0111_comparison_dec.csv` | 9,660 | Paired CPU/GPU decimation comparison records. |
| `4070/cmp_tetwild_0111_4070_new.csv` | 9,768 | Paired CPU/GPU TetWild comparison records. |
| `4070/thinking10k_gpu_dec_0111_mixed_4070.csv` | 9,969 | Raw GPU decimation records on RTX 4070. |
| `4070/thinking10k_gpu_tetwild_0111_4070.csv` | 9,836 | Raw GPU TetWild-boundary records on RTX 4070. |
| `5090/thinking10k_gpu_tetwild_1216_5090 (3).csv` | 9,836 | Raw GPU TetWild-boundary records on RTX 5090. |
| `5090/tk_gpu_obj_dec_1216_5090 (3).csv` | 9,970 | Raw GPU 50%-decimation records on RTX 5090. |
| `cpu/tk_cpu_obj_dec_new.csv` | 9,674 | CPU decimation records. |
| `cpu/tk_cpu_tetwild_1213.csv` | 9,836 | CPU TetWild-boundary records. |

The raw GPU CSV files store fields such as `TotalRuntime_ms`, `Final_Upper_HD`, `Final_Lower_HD`, `NormDiff`, `InitTime_ms`, `MainLoopTime_ms`, `InitialQueueSize`, and `outOfMemory`.  The paired comparison CSV files additionally store CPU/GPU times, bounds, and speedup fields.

## Representative IDs

- `97674` appears in `4070/0111_comparison_dec.csv`, as an archived decimation comparison record.  Its exact archived source/target OBJ pair is included under [../representative-inputs/decimation-97674/](../representative-inputs/decimation-97674/).
- `1087144` appears in `5090/thinking10k_gpu_tetwild_1216_5090 (3).csv`, as an archived TetWild-boundary GPU record.

These IDs are retained to make the archived records auditable.  The `1087144` OBJ pair is not included; see [../../DATA_ACCESS.md](../../DATA_ACCESS.md) for the externally hosted source and TetWild acquisition route.

## Source inputs and licensing

The project's sample-mesh attribution points to:

- Thingi10K: https://ten-thousand-models.appspot.com/
- TetWild 10k surface-mesh output set: https://wildmeshing.github.io/tetwild/

The source assets remain subject to their original availability and licensing terms.  Before distributing any missing mesh input pair, verify the license for that specific model and transformed asset.  The bundled `97674` pair carries its source attribution and asset-specific notice in its own directory; no missing source mesh has been inferred, regenerated, or downloaded by this repository update.

## Use and caveats

Run `scripts/summarize_historical_results.ps1` from the repository root to validate the inventory and generate a local summary.  Before quoting a result as a final-paper result, verify all of the following:

1. the source mesh pair and its version;
2. the code revision and solver configuration;
3. the GPU/CPU and timing definition; and
4. the final-paper filtering and aggregation rule.

Rows with `outOfMemory != 0`, nonzero `NormDiff`, missing CPU results, or a timeout must not be silently treated as successful comparisons.
