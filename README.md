# gpu-hausdorff

Official implementation of "GPU-accelerated Certified Hausdorff Distance Between Triangle Meshes".

This repository contains a CUDA/C++ implementation of GPU-accelerated certified Hausdorff distance computation between triangle meshes.

Naming used in this repository:
- project title: `GPU-accelerated Certified Hausdorff Distance Between Triangle Meshes`
- CMake project: `GpuAcceleratedCertifiedHausdorffDistance`
- executable: `gpu_certified_hausdorff`

The current executable:
- loads two OBJ meshes,
- builds a CPU BVH for the target mesh,
- runs a GPU branch-and-bound solver,
- reports certified lower and upper bounds for the one-sided Hausdorff distance from mesh A to mesh B,
- prints machine-readable performance data at the end of the run.

## Features

- CUDA-accelerated iterative branch-and-bound pipeline
- Certified lower and upper Hausdorff distance bounds
- CPU BVH construction for the target mesh
- GPU work-queue scheduling with midpoint and longest-edge subdivision
- Performance summary emitted as structured text

## Prerequisites & Tested Environment

  **Prerequisites:**
  - A C++17 compatible host compiler
  - A CUDA-capable GPU
  - CMake (Note: The `CMakeLists.txt` currently specifies `VERSION 3.31`, but you can safely lower this in the file if you are using an older CMake version).

  **Tested Environment:**
  We have successfully compiled and tested this project under the following setup:
  - Windows 11 with Visual Studio 2022
  - CMake 3.31
  - NVIDIA CUDA Toolkit 13.1

## Third-Party Dependencies

The repository vendors the dependencies it currently uses:

- `External/glm` for math types and transforms
- `CudaBase/` helper headers for CUDA utility functions

No package manager is required for the current setup.

## Build

Configure:

```powershell
cmake -S . -B build
```

Build a Release executable:

```powershell
cmake --build build --config Release
```

The executable will be generated at:

```text
build/Release/gpu_certified_hausdorff.exe
```

## Run

Command line:

```text
gpu_certified_hausdorff.exe <path_to_model_A.obj> <path_to_model_B.obj> <percentage_of_max_queue_size> <tolerance>
```

Arguments:

- `path_to_model_A.obj`: source mesh
- `path_to_model_B.obj`: target mesh
- `percentage_of_max_queue_size`: fraction of available GPU memory used for the work queue, for example `0.8`
- `tolerance`: normalized convergence threshold, for example `1e-6`

Example:

```powershell
.\meshes\107100.obj .\meshes\107100_sf.obj 0.8 1e-6
```

## Output

The program prints progress information during initialization and emits a structured performance block at the end:

```text
---PERFORMANCE_DATA_START---
{
  ...
}
---PERFORMANCE_DATA_END---
```

The block includes:

- mesh name
- vertex and face counts
- total runtime
- initialization stage timings
- iteration count
- final lower and upper Hausdorff bounds
- normalized gap
- out-of-memory flag

## Repository Layout

```text
.
|- CMakeLists.txt
|- main.cu
|- MyCuda/              # CUDA kernels and solver logic
|- render/src/          # OBJ loading and mesh utilities
|- External/            # vendored third-party headers
|- CudaBase/            # CUDA helper headers
|- meshes/              # sample input meshes
|- data/representative-inputs/ # license-attributed reproducibility inputs
|- data/                # historical precomputed benchmark records
`- scripts/             # utility scripts
```

## Sample Meshes

The repository includes sample OBJ files under `meshes/`.

Source attribution:

- `107100.obj`: https://ten-thousand-models.appspot.com/detail.html?file_id=107100
- `107100_sf.obj`: https://wildmeshing.github.io/tetwild/ under the 10k surface mesh output set

## Reproducibility and historical benchmark data

See [REPLICABILITY.md](REPLICABILITY.md) for the supported platform, build steps, and the current reproducibility scope.  The historical precomputed benchmark CSV files are documented in [data/historical-benchmarks/README.md](data/historical-benchmarks/README.md).

To validate and summarize those CSV files without running the CUDA solver:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\summarize_historical_results.ps1
```

The resulting report is written under `artifacts/` (which is intentionally ignored by Git).  This script parses prior experiment records only; it does not execute a new benchmark or by itself establish an exact reproduction of every number in the final paper.

## Representative reproducibility case

The repository includes an archived, license-attributed input pair for Thingi10K model `97674`: the original historical OBJ and its historical 50%-decimation target.  The exact files, checksums, provenance, and source-license notice are in [data/representative-inputs/decimation-97674/](data/representative-inputs/decimation-97674/).

To build the executable, run this one representative case, validate the certificate fields, and write a small results table, use the parameterless script:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\reproduce_representative_table.ps1
```

The script verifies the shipped input checksums before invoking the solver.  It writes `artifacts/representative-case/result.json` and `artifacts/representative-case/result.md`, and checks that the run did not report out-of-memory, that the normalized gap is at most `1e-6`, and that the lower bound does not exceed the upper bound.  Runtime is intentionally not compared against a fixed value because it depends on the GPU and software environment.  This command runs the CUDA solver; it was not run while adding the documentation and data files.

For the full-corpus acquisition and preparation path, including the separately hosted TetWild inputs, see [DATA_ACCESS.md](DATA_ACCESS.md) and [scripts/data-preparation/README.md](scripts/data-preparation/README.md).

## Notes

- The solver computes a one-sided Hausdorff distance from mesh A to mesh B.
- Some compiler warnings may still come from vendored third-party headers such as GLM or from CUDA toolchain headers.
