#pragma once

#include <string>
#include <vector>

#include "Model.h"
#include "Type.cuh"

// ============================================================================
// ComputationManager
// ============================================================================
// Manages GPU-accelerated certified Hausdorff distance computation.
//
// Pipeline:
//   1. init()  - Load models, build the BVH, allocate GPU memory
//   2. run()   - Execute the iterative B&B solver
//   3. result  - Populate m_final_hd_lower and m_final_hd_upper

class ComputationManager
{
public:
    ComputationManager();
    ~ComputationManager();

    /// Initialize with two mesh files. Returns true on success.
    bool init(const std::string& modelA_path, const std::string& modelB_path);

    /// Execute the iterative B&B Hausdorff distance solver.
    void run();

    // ====== Input Models ======
    Model m_modelA;  ///< Source mesh (compute HD from A to B)
    Model m_modelB;  ///< Target mesh

    // ====== Results ======
    int   m_total_iterations = 0;
    float m_final_hd_lower   = 0.0f;   ///< Final certified lower bound
    float m_final_hd_upper   = 0.0f;   ///< Final certified upper bound
    float m_normal_diff      = 0.0f;   ///< Normalized gap: (upper - lower) / dA

    // ====== Configuration ======
    float percentage_of_max_queue_size = 0.7f;  ///< Fraction of free GPU memory to use
    float m_tolerance = 1e-5f;                  ///< Convergence threshold (normalized)
    bool  outOfMemory = false;                  ///< Set true if memory limit exceeded
    float m_dA = 1.0f;                          ///< Bounding box diagonal of mesh A

    /// Per-stage initialization timing breakdown
    struct InitProfileStats
    {
        double load_models_ms       = 0.0;
        double scene_params_ms      = 0.0;
        double build_bvh_cpu_ms     = 0.0;
        double alloc_fixed_gpu_ms   = 0.0;
        double calc_max_queue_ms    = 0.0;
        double alloc_dynamic_gpu_ms = 0.0;
        double transfer_to_gpu_ms   = 0.0;
    };
    InitProfileStats m_init_profile;

private:
    // ====== Private Methods ======
    void cleanup();
    void allocateFixedGpuMemory();
    void calculateMaxQueueSize();
    void allocateDynamicGpuMemory();
    void transferDataToGpu(const std::vector<float3>& sorted_vertices_B,
                           const std::vector<g_box>& host_bvh_nodes_B) const;
    void calculateInitialLowerBound();

    // ====== CPU State ======
    bool   m_is_initialized = false;
    int    m_deepB = 0;
    size_t m_max_queue_size = 0;

    std::vector<int> m_permutation_B;  ///< BVH reordering permutation for mesh B

    // ====== Host Readback Variables (plain host memory) ======
    int   h_survivor_count = 0;
    float h_l_sq           = 0.0f;    ///< Lower bound squared
    float h_u_real         = 0.0f;    ///< Upper bound (real distance)

    // ====== Scene Parameters (for Morton code computation) ======
    float3 m_scene_min_box    = make_float3(0, 0, 0);
    float3 m_scene_extent_inv = make_float3(0, 0, 0);

    // ====== GPU - Mesh A ======
    float3* d_verticesA              = nullptr;
    uint3*  d_trianglesA_indexed     = nullptr;
    int*    d_all_vertex_tri_indices = nullptr;

    // ====== GPU - Mesh B (SoA for coalesced access) ======
    float*          d_verticesB_raw = nullptr;
    MeshVerticesSoA d_verticesB_soa{};
    g_box*          d_bvhB       = nullptr;
    int*            d_neighborsB = nullptr;

    // ====== GPU - Work Queue (double-buffered SoA) ======
    float* d_raw_storage_1 = nullptr;
    float* d_raw_storage_2 = nullptr;
    TriangleWorkQueueSoA d_soa_buffer_1{};
    TriangleWorkQueueSoA d_soa_buffer_2{};

    // ====== GPU - Counters and Bounds ======
    int*   d_triangle_count_in     = nullptr;
    int*   d_triangle_count_out    = nullptr;
    int*   d_survivor_count        = nullptr;
    float* d_global_lower_bound_sq = nullptr;
    float* d_global_upper_bound    = nullptr;
    int*   d_counters              = nullptr;   ///< [0]: total active, [1]: midpoint count
    float* d_special_floats        = nullptr;   ///< [0]: FLT_MAX, [1]: -FLT_MAX
    bool*  d_converged_flag        = nullptr;

    // ====== GPU - Sorting Buffers (double-buffered for CUB) ======
    uint32_t* d_morton_keys     = nullptr;
    uint32_t* d_morton_keys_alt = nullptr;
    int*      d_indices         = nullptr;
    int*      d_indices_alt     = nullptr;

    // ====== GPU - Priority Sort Buffers ======
    float*    d_survivor_uppers   = nullptr;
    float*    d_uppers_temp       = nullptr;
    float*    d_uppers_sort_alt   = nullptr;
    uint32_t* d_combined_keys     = nullptr;
    uint32_t* d_combined_keys_alt = nullptr;

    // ====== GPU - CUB Temporary Storage ======
    void*  d_cub_temp_storage     = nullptr;
    size_t cub_temp_storage_bytes = 0;

    // ====== CUDA Streams and Events ======
    cudaStream_t m_stream_main        = nullptr;
    cudaStream_t m_stream_midpoint    = nullptr;
    cudaStream_t m_stream_longest     = nullptr;
    cudaEvent_t  m_event_permute_done = nullptr;
    cudaEvent_t  m_event_mid_done     = nullptr;
    cudaEvent_t  m_event_long_done    = nullptr;
};

// ============================================================================
// Helper Macro for GPU Memory Cleanup
// ============================================================================
#define FREE_CUDA_MEMORY(ptr) \
    if (ptr) { cudaFree(ptr); ptr = nullptr; }
