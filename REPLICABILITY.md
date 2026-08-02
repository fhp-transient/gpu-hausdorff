# Reproducibility Notes

This repository contains the official CUDA/C++ implementation of *GPU-accelerated Certified Hausdorff Distance Between Triangle Meshes* by Haopeng Fan, Min Tang, Leonardo Sacht, Qiang Zou, Ruofeng Tong, and Peng Du.

## Supported platform

The repository currently supports **Windows**.  The documented tested environment is:

- Windows 11
- Visual Studio 2022
- CMake 3.31
- NVIDIA CUDA Toolkit 13.1
- A CUDA-capable NVIDIA GPU

Build the release executable from the repository root:

```powershell
cmake -S . -B build
cmake --build build --config Release
```

The executable is `build/Release/gpu_certified_hausdorff.exe`.  It takes two OBJ paths, a GPU queue-memory fraction, and a normalized tolerance; see the [README](README.md#run) for the command-line contract.

## Included sample meshes

`meshes/107100.obj` and `meshes/107100_sf.obj` are small sample inputs for checking a local build.  They are not claimed to be the source inputs for a paper figure or table.

## Representative executable result

`data/representative-inputs/decimation-97674/` contains a source/target OBJ pair for a representative 50%-decimation case.  The pair is an archived historical input pair, not a file regenerated during this repository update.  Its SHA-256 values, model attribution, and asset-specific licensing notice are recorded next to the meshes.

From the repository root, use the following parameterless script to build the executable and generate a representative result table:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\reproduce_representative_table.ps1
```

The script verifies the two file checksums, configures and builds a Release executable, runs it with queue-memory fraction `0.9` and normalized tolerance `1e-6`, then writes `artifacts/representative-case/result.json` and `artifacts/representative-case/result.md`.  It fails if the run reports out-of-memory, if `NormDiff > 1e-6`, or if the reported lower bound is greater than the upper bound.  It deliberately does not require a fixed runtime or a byte-identical regenerated target mesh, because timing and mesh-export details vary by environment.

The script was added for reviewers to run; it was not executed while adding the data and documentation to this repository.

## Historical benchmark records

`data/historical-benchmarks/` contains CSV files copied verbatim from archived prior experimental runs on RTX 3060, RTX 4070, RTX 5090, and CPU configurations.  They are provided as precomputed data for inspection and aggregation; no solver was run when these files were added to this repository.

Run the following parameterless script to validate the CSV schema and emit a summary of the archived records:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\summarize_historical_results.ps1
```

The script only reads CSV files and writes `artifacts/historical-benchmarks/summary.md`; it does **not** build or run the CUDA solver.

## Important scope limitation

The archive does not bundle the original OBJ pairs for every recorded model ID.  In particular, the separately hosted TetWild target for `1087144` is not included as a repository asset, because its exact source archive version and redistribution terms have not been pinned here.  The acquisition route for source models and TetWild outputs is documented in [DATA_ACCESS.md](DATA_ACCESS.md).

Archived values can differ from values in a later manuscript revision because of filtering, hardware, configuration, or code-version differences.  Therefore, the included data must not be represented as an automatic, exact replication of every final-paper figure or table without first reconciling the corresponding inputs, configuration, and final reference values.

For source attribution and a file-by-file inventory, see [data/historical-benchmarks/README.md](data/historical-benchmarks/README.md).
