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

## Historical benchmark records

`data/historical-benchmarks/` contains CSV files copied verbatim from archived prior experimental runs on RTX 3060, RTX 4070, RTX 5090, and CPU configurations.  They are provided as precomputed data for inspection and aggregation; no solver was run when these files were added to this repository.

Run the following parameterless script to validate the CSV schema and emit a summary of the archived records:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\summarize_historical_results.ps1
```

The script only reads CSV files and writes `artifacts/historical-benchmarks/summary.md`; it does **not** build or run the CUDA solver.

## Important scope limitation

The archive does not bundle the original OBJ pairs for all recorded model IDs, including the representative IDs `97674` and `1087144`.  In addition, archived values can differ from values in a later manuscript revision because of filtering, hardware, configuration, or code-version differences.  Therefore, the included data must not be represented as an automatic, exact replication of every final-paper figure or table without first reconciling the corresponding inputs, configuration, and final reference values.

For source attribution and a file-by-file inventory, see [data/historical-benchmarks/README.md](data/historical-benchmarks/README.md).
