// ============================================================================
// ComputationManager.cu
// GPU-accelerated certified Hausdorff distance with a sorted wavefront B&B solver.
// ============================================================================

#include "ComputationManager.cuh"

#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>

#include <cub/cub.cuh>

#include "Type.cuh"
#include "utils.cuh"
#include "BvhBuilder.cuh"
#include "HausdorffDistance.cuh"
#include "helper_cuda.h"

#include <chrono>

namespace
{
    /// Lightweight CPU timer for profiling initialization stages.
    struct CpuScopedTimer
    {
        using Clock = std::chrono::high_resolution_clock;
        Clock::time_point t0;
        void   tic()          { t0 = Clock::now(); }
        double toc_ms() const { return std::chrono::duration_cast<std::chrono::microseconds>(
                                    Clock::now() - t0).count() / 1000.0; }
    };
    // ========================================================================
    // Morton Code Helpers
    // ========================================================================

    /// Expand 10-bit integer to 30 bits with 2 zeros between each bit.
    __device__ __forceinline__ uint32_t expandBits(uint32_t v)
    {
        v = (v * 0x00010001u) & 0xFF0000FFu;
        v = (v * 0x00000101u) & 0x0F00F00Fu;
        v = (v * 0x00000011u) & 0xC30C30C3u;
        v = (v * 0x00000005u) & 0x49249249u;
        return v;
    }

    /// Compute 30-bit Morton code from 3D world-space position.
    __device__ __forceinline__ uint32_t morton3D(
        float x, float y, float z,
        float3 scene_min, float3 scene_inv_extent)
    {
        float nx = __saturatef((x - scene_min.x) * scene_inv_extent.x);
        float ny = __saturatef((y - scene_min.y) * scene_inv_extent.y);
        float nz = __saturatef((z - scene_min.z) * scene_inv_extent.z);

        uint32_t xi = __float2uint_rn(nx * 1023.0f);
        uint32_t yi = __float2uint_rn(ny * 1023.0f);
        uint32_t zi = __float2uint_rn(nz * 1023.0f);

        return (expandBits(xi) << 2) | (expandBits(yi) << 1) | expandBits(zi);
    }

    // ========================================================================
    // SoA Buffer Management
    // ========================================================================

    /// Bind SoA pointers to a contiguous GPU memory block.
    /// Layout: [p0x|p0y|p0z|p1x|p1y|p1z|p2x|p2y|p2z|idx0|idx1|idx2]
    void bindSoAPointers(TriangleWorkQueueSoA& soa, float* base_ptr, size_t n)
    {
        float* f = base_ptr;
        soa.p0x = f; f += n;
        soa.p0y = f; f += n;
        soa.p0z = f; f += n;
        soa.p1x = f; f += n;
        soa.p1y = f; f += n;
        soa.p1z = f; f += n;
        soa.p2x = f; f += n;
        soa.p2y = f; f += n;
        soa.p2z = f; f += n;

        int* i = reinterpret_cast<int*>(f);
        soa.tri_idx0 = i; i += n;
        soa.tri_idx1 = i; i += n;
        soa.tri_idx2 = i;
    }

    // ========================================================================
    // GPU Kernels - Sorting and Scheduling
    // ========================================================================

    /// Fused kernel: generate composite sort key [Priority(1)|Mode(1)|Morton(30)],
    /// initialize sort indices, and count active/midpoint items via warp reduction.
    __global__ void kernel_generate_less_keys(
        int num_items,
        TriangleWorkQueueSoA queue,
        const float* __restrict__ uppers,
        const float* __restrict__ d_threshold_val_ptr,
        float3 scene_min, float3 scene_inv_extent,
        uint32_t* out_keys, int* out_indices, int* d_counters)
    {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;
        int lane_id = threadIdx.x & 31;
        int warp_id = threadIdx.x >> 5;

        __shared__ int s_warp_active[32];
        __shared__ int s_warp_mid[32];
        if (threadIdx.x < 32)
        {
            s_warp_active[threadIdx.x] = 0;
            s_warp_mid[threadIdx.x] = 0;
        }
        __syncthreads();

        int is_active = 0, is_mid = 0;

        if (idx < num_items)
        {
            out_indices[idx] = idx;

            // Broadcast threshold (all threads read the same address)
            float threshold_val = __ldg(d_threshold_val_ptr);

            // Load all vertex data once to avoid redundant global reads
            float p0x = queue.p0x[idx], p0y = queue.p0y[idx], p0z = queue.p0z[idx];
            float p1x = queue.p1x[idx], p1y = queue.p1y[idx], p1z = queue.p1z[idx];
            float p2x = queue.p2x[idx], p2y = queue.p2y[idx], p2z = queue.p2z[idx];

            // Compute centroid Morton code
            constexpr float ONE_THIRD = 0.33333334f;
            float cx = (p0x + p1x + p2x) * ONE_THIRD;
            float cy = (p0y + p1y + p2y) * ONE_THIRD;
            float cz = (p0z + p1z + p2z) * ONE_THIRD;
            uint32_t morton30 = morton3D(cx, cy, cz, scene_min, scene_inv_extent);

            // Priority: ub <= threshold means active, otherwise deferred.
            float my_ub = uppers[idx];
            uint32_t priority_bit = (my_ub > threshold_val);

            // Use midpoint for regular triangles and longest-edge subdivision for thin ones.
            float3 p0 = {p0x, p0y, p0z};
            float3 p1 = {p1x, p1y, p1z};
            float3 p2 = {p2x, p2y, p2z};
            SubdivMode mode = HausdorffQuery::choose_mode_fast_inline(p0, p1, p2);
            uint32_t mode_bit = (mode != SUBDIV_MIDPOINT);

            // Composite key: [Priority(1) | Mode(1) | Morton(30)]
            out_keys[idx] = (priority_bit << 31) | (mode_bit << 30) | (morton30 & 0x3FFFFFFFu);

            // Branchless counting via bit ops
            is_active = (priority_bit == 0);
            is_mid = is_active & (mode_bit == 0);
        }

        // Warp-level reduction
        unsigned active_mask = __ballot_sync(0xFFFFFFFF, is_active);
        unsigned mid_mask    = __ballot_sync(0xFFFFFFFF, is_mid);
        if (lane_id == 0)
        {
            s_warp_active[warp_id] = __popc(active_mask);
            s_warp_mid[warp_id]    = __popc(mid_mask);
        }
        __syncthreads();

        // Block-level reduction (first warp only)
        if (warp_id == 0)
        {
            int num_warps = blockDim.x >> 5;
            int local_active = (lane_id < num_warps) ? s_warp_active[lane_id] : 0;
            int local_mid    = (lane_id < num_warps) ? s_warp_mid[lane_id]    : 0;

#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                local_active += __shfl_down_sync(0xFFFFFFFF, local_active, offset);
                local_mid    += __shfl_down_sync(0xFFFFFFFF, local_mid,    offset);
            }

            if (lane_id == 0)
            {
                if (local_active > 0) atomicAdd(&d_counters[0], local_active);
                if (local_mid    > 0) atomicAdd(&d_counters[1], local_mid);
            }
        }
    }

    // ========================================================================
    // GPU Kernels - SoA Permutation and Triangle Copy
    // ========================================================================

    /// Fused gather-permute: dst[i] = src[indices[i]] for all SoA fields.
    __global__ void kernel_permute_fused(
        TriangleWorkQueueSoA src, TriangleWorkQueueSoA dst,
        const int* __restrict__ indices, int num_items)
    {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= num_items) return;

        int old = indices[idx];

        // Batch load from source
        float v0x = src.p0x[old], v0y = src.p0y[old], v0z = src.p0z[old];
        float v1x = src.p1x[old], v1y = src.p1y[old], v1z = src.p1z[old];
        float v2x = src.p2x[old], v2y = src.p2y[old], v2z = src.p2z[old];
        int t0 = src.tri_idx0[old], t1 = src.tri_idx1[old], t2 = src.tri_idx2[old];

        // Batch store to destination
        dst.p0x[idx] = v0x; dst.p0y[idx] = v0y; dst.p0z[idx] = v0z;
        dst.p1x[idx] = v1x; dst.p1y[idx] = v1y; dst.p1z[idx] = v1z;
        dst.p2x[idx] = v2x; dst.p2y[idx] = v2y; dst.p2z[idx] = v2z;
        dst.tri_idx0[idx] = t0; dst.tri_idx1[idx] = t1; dst.tri_idx2[idx] = t2;
    }

    /// Device helper: copy a single triangle between SoA buffers.
    __device__ __forceinline__ void device_copy_triangle(
        TriangleWorkQueueSoA in, int ri,
        TriangleWorkQueueSoA out, int wi)
    {
        float v0x = in.p0x[ri], v0y = in.p0y[ri], v0z = in.p0z[ri];
        float v1x = in.p1x[ri], v1y = in.p1y[ri], v1z = in.p1z[ri];
        float v2x = in.p2x[ri], v2y = in.p2y[ri], v2z = in.p2z[ri];
        int   t0  = in.tri_idx0[ri], t1 = in.tri_idx1[ri], t2 = in.tri_idx2[ri];

        out.p0x[wi] = v0x; out.p0y[wi] = v0y; out.p0z[wi] = v0z;
        out.p1x[wi] = v1x; out.p1y[wi] = v1y; out.p1z[wi] = v1z;
        out.p2x[wi] = v2x; out.p2y[wi] = v2y; out.p2z[wi] = v2z;
        out.tri_idx0[wi] = t0; out.tri_idx1[wi] = t1; out.tri_idx2[wi] = t2;
    }

    /// Passthrough kernel for deferred triangles: copies without subdivision.
    /// Also writes total output count for the subsequent cull kernel.
    __global__ void kernel_passthrough_blind(
        TriangleWorkQueueSoA input,
        const int* __restrict__ d_counters,
        int num_survivors, int max_queue_size,
        TriangleWorkQueueSoA output,
        int* d_total_output_count)
    {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;

        // Read active count (cached broadcast)
        int total_active = __ldg(&d_counters[0]);

        // Replicate OOM-aware quota logic (must match Mid/Long kernels)
        long long available = (long long)max_queue_size - num_survivors;
        int max_subdiv = (available >= 3) ? (int)(available / 3) : 0;
        max_subdiv = min(max_subdiv, num_survivors);
        int num_priority = min(total_active, max_subdiv);

        // Thread 0 writes the total output count
        if (idx == 0 && d_total_output_count)
        {
            int num_deferred = num_survivors - num_priority;
            *d_total_output_count = (num_priority * 4) + num_deferred;
        }

        if (idx >= num_survivors) return;

        // Deferred triangles: index >= num_priority
        if (idx >= num_priority)
        {
            int write_idx = (num_priority * 4) + (idx - num_priority);
            if (write_idx < max_queue_size)
            {
                device_copy_triangle(input, idx, output, write_idx);
            }
        }
    }
} // end anonymous namespace

// ============================================================================
// Constructor / Destructor
// ============================================================================

ComputationManager::ComputationManager() = default;

ComputationManager::~ComputationManager()
{
    cleanup();
}

// ============================================================================
// Memory Calculation
// ============================================================================

void ComputationManager::calculateMaxQueueSize()
{
    size_t free_mem, total_mem;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess)
    {
        std::cerr << "  Warning: cudaMemGetInfo failed, assuming 1 GB" << std::endl;
        free_mem = 1024ULL * 1024 * 1024;
    }
    std::cout << "  Remaining GPU memory: " << free_mem / (1024.0 * 1024.0) << " MB" << std::endl;

    // Per-triangle memory budget:
    //   Work queue (double-buffered): 12 floats x 2 = 96 B
    //   Sorting buffers:              2 uint32 + 2 int = 16 B
    //   Priority sort:                3 float + 2 uint32 = 20 B
    //   Total: 132 B
    constexpr size_t BYTES_PER_TRI = 12 * sizeof(float) * 2  // work queue
                                   + 2 * sizeof(uint32_t) + 2 * sizeof(int)  // sort
                                   + 3 * sizeof(float) + 2 * sizeof(uint32_t);  // priority
    constexpr size_t CUB_RESERVE = 10ULL * 1024 * 1024;

    size_t usable = static_cast<size_t>(free_mem * percentage_of_max_queue_size);
    if (usable > CUB_RESERVE) usable -= CUB_RESERVE;

    m_max_queue_size = usable / BYTES_PER_TRI;
    if (m_max_queue_size < 1024)
    {
        std::cerr << "  Warning: Very limited GPU memory" << std::endl;
        m_max_queue_size = 1024;
    }

    std::cout << "  Bytes per triangle: " << BYTES_PER_TRI << std::endl;
    std::cout << "  Max queue size: " << m_max_queue_size << " triangles" << std::endl;
}

// ============================================================================
// GPU Memory Allocation - Dynamic (work queues, sorting buffers)
// ============================================================================

void ComputationManager::allocateDynamicGpuMemory()
{
    constexpr size_t ATTRIBS = 12;  // 9 coords + 3 indices
    size_t buf_bytes = m_max_queue_size * ATTRIBS * sizeof(float);

    // Work queue double buffers
    checkCudaErrors(cudaMalloc(&d_raw_storage_1, buf_bytes));
    checkCudaErrors(cudaMalloc(&d_raw_storage_2, buf_bytes));
    bindSoAPointers(d_soa_buffer_1, d_raw_storage_1, m_max_queue_size);
    bindSoAPointers(d_soa_buffer_2, d_raw_storage_2, m_max_queue_size);

    // Sorting buffers (double-buffered for CUB)
    checkCudaErrors(cudaMalloc(&d_morton_keys,     m_max_queue_size * sizeof(uint32_t)));
    checkCudaErrors(cudaMalloc(&d_morton_keys_alt,  m_max_queue_size * sizeof(uint32_t)));
    checkCudaErrors(cudaMalloc(&d_indices,          m_max_queue_size * sizeof(int)));
    checkCudaErrors(cudaMalloc(&d_indices_alt,      m_max_queue_size * sizeof(int)));

    // Priority sort buffers
    checkCudaErrors(cudaMalloc(&d_survivor_uppers,   m_max_queue_size * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_uppers_temp,       m_max_queue_size * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_uppers_sort_alt,   m_max_queue_size * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_combined_keys,     m_max_queue_size * sizeof(uint32_t)));
    checkCudaErrors(cudaMalloc(&d_combined_keys_alt, m_max_queue_size * sizeof(uint32_t)));

    // CUB temporary storage (allocate max of all required sizes)
    size_t s1 = 0, s2 = 0, s3 = 0;
    cub::DoubleBuffer<uint32_t> dk(nullptr, nullptr);
    cub::DoubleBuffer<int>      dv(nullptr, nullptr);
    cub::DoubleBuffer<float>    df(nullptr, nullptr);
    cub::DeviceRadixSort::SortPairs(nullptr, s1, dk, dv, m_max_queue_size);
    cub::DeviceRadixSort::SortKeys(nullptr, s2, df, m_max_queue_size);
    cub::DeviceRadixSort::SortPairs(nullptr, s3, dk, dv, m_max_queue_size);
    cub_temp_storage_bytes = std::max({s1, s2, s3});
    checkCudaErrors(cudaMalloc(&d_cub_temp_storage, cub_temp_storage_bytes));

    std::cout << "  Dynamic allocation completed." << std::endl;
}

// ============================================================================
// GPU Memory Allocation - Fixed (model data, counters, streams)
// ============================================================================

void ComputationManager::allocateFixedGpuMemory()
{
    // CUDA streams and events
    checkCudaErrors(cudaStreamCreateWithFlags(&m_stream_main,     cudaStreamNonBlocking));
    checkCudaErrors(cudaStreamCreateWithFlags(&m_stream_midpoint, cudaStreamNonBlocking));
    checkCudaErrors(cudaStreamCreateWithFlags(&m_stream_longest,  cudaStreamNonBlocking));
    checkCudaErrors(cudaEventCreateWithFlags(&m_event_permute_done, cudaEventDisableTiming));
    checkCudaErrors(cudaEventCreateWithFlags(&m_event_mid_done,     cudaEventDisableTiming));
    checkCudaErrors(cudaEventCreateWithFlags(&m_event_long_done,    cudaEventDisableTiming));

    // Mesh A
    checkCudaErrors(cudaMalloc(&d_verticesA,            m_modelA.m_num_vtx * sizeof(float3)));
    checkCudaErrors(cudaMalloc(&d_trianglesA_indexed,   m_modelA.m_num_tri * sizeof(uint3)));
    checkCudaErrors(cudaMalloc(&d_all_vertex_tri_indices, m_modelA.m_num_vtx * sizeof(int)));

    // Mesh B (SoA vertices + BVH + adjacency)
    size_t nv = m_modelB.m_num_tri * 3;
    checkCudaErrors(cudaMalloc(&d_verticesB_raw, nv * 3 * sizeof(float)));
    d_verticesB_soa.x = d_verticesB_raw;
    d_verticesB_soa.y = d_verticesB_raw + nv;
    d_verticesB_soa.z = d_verticesB_raw + nv * 2;

    size_t totalNodesB = 1ULL << m_deepB;
    checkCudaErrors(cudaMalloc(&d_bvhB,       totalNodesB * sizeof(g_box)));
    checkCudaErrors(cudaMalloc(&d_neighborsB,  m_modelB.m_num_tri * 3 * sizeof(int)));

    // Counters and bounds
    checkCudaErrors(cudaMalloc(&d_triangle_count_in,     sizeof(int)));
    checkCudaErrors(cudaMalloc(&d_triangle_count_out,    sizeof(int)));
    checkCudaErrors(cudaMalloc(&d_survivor_count,        sizeof(int)));
    checkCudaErrors(cudaMalloc(&d_global_lower_bound_sq, sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_global_upper_bound,    sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_counters,              2 * sizeof(int)));
    checkCudaErrors(cudaMalloc(&d_converged_flag,        sizeof(bool)));

    // Special threshold sentinels: [FLT_MAX, -FLT_MAX]
    checkCudaErrors(cudaMalloc(&d_special_floats, 2 * sizeof(float)));
    float specials[2] = {FLT_MAX, -FLT_MAX};
    checkCudaErrors(cudaMemcpy(d_special_floats, specials, 2 * sizeof(float), cudaMemcpyHostToDevice));

    std::cout << "  Fixed allocation completed." << std::endl;
}

// ============================================================================
// Cleanup
// ============================================================================

void ComputationManager::cleanup()
{
    // GPU memory
    FREE_CUDA_MEMORY(d_verticesA);
    FREE_CUDA_MEMORY(d_trianglesA_indexed);
    FREE_CUDA_MEMORY(d_all_vertex_tri_indices);
    FREE_CUDA_MEMORY(d_verticesB_raw);
    FREE_CUDA_MEMORY(d_bvhB);
    FREE_CUDA_MEMORY(d_neighborsB);
    FREE_CUDA_MEMORY(d_triangle_count_in);
    FREE_CUDA_MEMORY(d_triangle_count_out);
    FREE_CUDA_MEMORY(d_survivor_count);
    FREE_CUDA_MEMORY(d_global_lower_bound_sq);
    FREE_CUDA_MEMORY(d_global_upper_bound);
    FREE_CUDA_MEMORY(d_counters);
    FREE_CUDA_MEMORY(d_special_floats);
    FREE_CUDA_MEMORY(d_converged_flag);
    FREE_CUDA_MEMORY(d_raw_storage_1);
    FREE_CUDA_MEMORY(d_raw_storage_2);
    FREE_CUDA_MEMORY(d_morton_keys);
    FREE_CUDA_MEMORY(d_morton_keys_alt);
    FREE_CUDA_MEMORY(d_indices);
    FREE_CUDA_MEMORY(d_indices_alt);
    FREE_CUDA_MEMORY(d_survivor_uppers);
    FREE_CUDA_MEMORY(d_uppers_temp);
    FREE_CUDA_MEMORY(d_uppers_sort_alt);
    FREE_CUDA_MEMORY(d_combined_keys);
    FREE_CUDA_MEMORY(d_combined_keys_alt);
    FREE_CUDA_MEMORY(d_cub_temp_storage);
    cub_temp_storage_bytes = 0;

    // Streams and events
    if (m_stream_main)     { cudaStreamDestroy(m_stream_main);     m_stream_main = nullptr; }
    if (m_stream_midpoint) { cudaStreamDestroy(m_stream_midpoint); m_stream_midpoint = nullptr; }
    if (m_stream_longest)  { cudaStreamDestroy(m_stream_longest);  m_stream_longest = nullptr; }
    if (m_event_permute_done) { cudaEventDestroy(m_event_permute_done); m_event_permute_done = nullptr; }
    if (m_event_mid_done)     { cudaEventDestroy(m_event_mid_done);     m_event_mid_done = nullptr; }
    if (m_event_long_done)    { cudaEventDestroy(m_event_long_done);    m_event_long_done = nullptr; }

    m_is_initialized = false;
    m_max_queue_size = 0;
}

// ============================================================================
// Initialization
// ============================================================================

bool ComputationManager::init(const std::string& modelA_path, const std::string& modelB_path)
{
    if (m_is_initialized) cleanup();
    m_is_initialized = false;
    m_init_profile = InitProfileStats{};

    CpuScopedTimer timer;

    // Step 1: Load models
    std::cout << "Step 1: Loading models..." << std::endl;
    glm::dvec3 align_center(0.0);
    timer.tic();
    if (!m_modelA.initModel(modelA_path, 1.0, glm::vec3(0.0f), false, &align_center, false, true, false))
    {
        std::cerr << "Error: Failed to load Model A" << std::endl;
        return false;
    }
    if (!m_modelB.initModel(modelB_path, 1.0, glm::vec3(0.0f), false, &align_center, true, true, false))
    {
        std::cerr << "Error: Failed to load Model B" << std::endl;
        return false;
    }
    m_init_profile.load_models_ms = timer.toc_ms();
    std::cout << "  A: " << m_modelA.m_num_vtx << " verts, " << m_modelA.m_num_tri << " tris" << std::endl;
    std::cout << "  B: " << m_modelB.m_num_vtx << " verts, " << m_modelB.m_num_tri << " tris" << std::endl;

    // Step 2: Compute scene parameters (bounding box, Morton normalization)
    std::cout << "Step 2: Scene parameters..." << std::endl;
    timer.tic();
    if (m_modelA.m_num_vtx > 0)
    {
        glm::vec3 lo = (*m_modelA.m_vtx)[0], hi = lo;
        for (const auto& v : *m_modelA.m_vtx) { lo = glm::min(lo, v); hi = glm::max(hi, v); }
        glm::vec3 ext = hi - lo;
        m_dA = glm::length(ext);
        m_scene_min_box = make_float3(lo.x, lo.y, lo.z);
        float sx = ext.x > 1e-8f ? ext.x * 1.001f : 1.0f;
        float sy = ext.y > 1e-8f ? ext.y * 1.001f : 1.0f;
        float sz = ext.z > 1e-8f ? ext.z * 1.001f : 1.0f;
        m_scene_extent_inv = make_float3(1.0f / sx, 1.0f / sy, 1.0f / sz);
    }
    m_init_profile.scene_params_ms = timer.toc_ms();

    // Step 3: Build BVH for mesh B on CPU
    std::cout << "Step 3: Building BVH for mesh B..." << std::endl;
    std::vector<float3> sorted_verts_B;
    std::vector<g_box>  host_bvh_B;
    timer.tic();
    BvhBuilder::buildOnCpu(m_modelB, m_deepB, sorted_verts_B, host_bvh_B, m_permutation_B);
    m_init_profile.build_bvh_cpu_ms = timer.toc_ms();

    // Steps 4-6: Allocate GPU memory.
    std::cout << "Step 4: Fixed GPU allocation..." << std::endl;
    timer.tic();
    allocateFixedGpuMemory();
    m_init_profile.alloc_fixed_gpu_ms = timer.toc_ms();

    std::cout << "Step 5: Queue size calculation..." << std::endl;
    timer.tic();
    calculateMaxQueueSize();
    m_init_profile.calc_max_queue_ms = timer.toc_ms();

    std::cout << "Step 6: Dynamic GPU allocation..." << std::endl;
    timer.tic();
    allocateDynamicGpuMemory();
    m_init_profile.alloc_dynamic_gpu_ms = timer.toc_ms();

    // Step 7: Transfer data to GPU
    std::cout << "Step 7: Transferring data..." << std::endl;
    timer.tic();
    transferDataToGpu(sorted_verts_B, host_bvh_B);
    m_init_profile.transfer_to_gpu_ms = timer.toc_ms();

    m_is_initialized = true;
    std::cout << "Initialization complete." << std::endl;
    return true;
}

// ============================================================================
// Host-to-Device Data Transfer
// ============================================================================

void ComputationManager::transferDataToGpu(
    const std::vector<float3>& sorted_vertices_B,
    const std::vector<g_box>& host_bvh_nodes_B) const
{
    // Mesh A
    checkCudaErrors(cudaMemcpy(d_verticesA, m_modelA.m_vtx->data(),
        m_modelA.m_num_vtx * sizeof(float3), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_trianglesA_indexed, m_modelA.m_tri->data(),
        m_modelA.m_num_tri * sizeof(uint3), cudaMemcpyHostToDevice));

    // Convert mesh B vertices from AoS to SoA on the host before upload.
    size_t nv = sorted_vertices_B.size();
    std::vector<float> hx(nv), hy(nv), hz(nv);
    for (size_t i = 0; i < nv; ++i)
    {
        hx[i] = sorted_vertices_B[i].x;
        hy[i] = sorted_vertices_B[i].y;
        hz[i] = sorted_vertices_B[i].z;
    }
    checkCudaErrors(cudaMemcpy(d_verticesB_raw,          hx.data(), nv * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_verticesB_raw + nv,     hy.data(), nv * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_verticesB_raw + nv * 2, hz.data(), nv * sizeof(float), cudaMemcpyHostToDevice));

    // BVH nodes
    checkCudaErrors(cudaMemcpy(d_bvhB, host_bvh_nodes_B.data(),
        host_bvh_nodes_B.size() * sizeof(g_box), cudaMemcpyHostToDevice));

    // Build adjacency map and remap to BVH order
    std::vector<int> raw_adj;
    BvhBuilder::buildAdjacencyMap(*m_modelB.m_tri, raw_adj);

    size_t nt = m_modelB.m_num_tri;
    std::vector<int> sorted_adj(nt * 3), inv_perm(nt);
    for (size_t i = 0; i < nt; ++i)
        inv_perm[m_permutation_B[i]] = static_cast<int>(i);
    for (size_t i = 0; i < nt; ++i)
    {
        int old_idx = m_permutation_B[i];
        for (int k = 0; k < 3; ++k)
        {
            int nbr = raw_adj[old_idx * 3 + k];
            sorted_adj[i * 3 + k] = (nbr != -1) ? inv_perm[nbr] : -1;
        }
    }
    checkCudaErrors(cudaMemcpy(d_neighborsB, sorted_adj.data(),
        sorted_adj.size() * sizeof(int), cudaMemcpyHostToDevice));

    // Initialize counters
    checkCudaErrors(cudaMemcpy(d_triangle_count_in, &m_modelA.m_num_tri, sizeof(int), cudaMemcpyHostToDevice));
    int zero = 0;
    checkCudaErrors(cudaMemcpy(d_triangle_count_out, &zero, sizeof(int), cudaMemcpyHostToDevice));
}

// ============================================================================
// Initial Lower Bound from Vertex Distances
// ============================================================================

void ComputationManager::calculateInitialLowerBound()
{
    float init_val = 0.0f;
    checkCudaErrors(cudaMemcpy(d_global_lower_bound_sq, &init_val, sizeof(float), cudaMemcpyHostToDevice));

    dim3 blocks((m_modelA.m_num_vtx + BLOK_DIM - 1) / BLOK_DIM);
    HausdorffQuery::kernel_calculate_distances_and_reduce<<<blocks, BLOK_DIM>>>(
        d_verticesA, m_modelA.m_num_vtx,
        d_bvhB, d_verticesB_soa, m_deepB,
        d_all_vertex_tri_indices,
        d_global_lower_bound_sq
    );
    checkCudaErrors(cudaGetLastError());

    // Read back lower bound (synchronous)
    checkCudaErrors(cudaMemcpy(&h_l_sq, d_global_lower_bound_sq, sizeof(float), cudaMemcpyDeviceToHost));
}

// ============================================================================
// Main B&B Iteration Loop
// ============================================================================

void ComputationManager::run()
{
    if (!m_is_initialized) return;

    float l_sq, u_real, l_real;

    // --- Step 1: Initial lower bound ---
    calculateInitialLowerBound();
    l_sq = h_l_sq;
    l_real = sqrtf(l_sq);

    // --- Step 2: Prepare initial work queue ---
    dim3 threads(BLOK_DIM);
    dim3 blocks((m_modelA.m_num_tri + BLOK_DIM - 1) / BLOK_DIM);

    HausdorffQuery::kernel_prepare_initial_queue_soa<<<blocks, threads, 0, m_stream_main>>>(
        d_verticesA, d_trianglesA_indexed,
        d_all_vertex_tri_indices,
        m_modelA.m_num_tri, d_soa_buffer_1
    );
    checkCudaErrors(cudaGetLastError());

    // --- Step 3: Pre-loop cull ---
    float zero = 0.0f;
    checkCudaErrors(cudaMemcpyAsync(d_global_upper_bound, &zero, sizeof(float), cudaMemcpyHostToDevice, m_stream_main));
    checkCudaErrors(cudaMemsetAsync(d_survivor_count, 0, sizeof(int), m_stream_main));

    HausdorffQuery::kernel_cull_and_updateUpperBound_Ptr_WithMode<<<blocks, threads, 0, m_stream_main>>>(
        d_soa_buffer_1, d_triangle_count_in, d_global_lower_bound_sq,
        d_verticesB_soa, d_neighborsB,
        d_soa_buffer_2, d_survivor_count, d_global_upper_bound,
        d_survivor_uppers, d_bvhB, m_deepB, nullptr
    );
    checkCudaErrors(cudaGetLastError());

    // Read back the initial state after the stream completes.
    checkCudaErrors(cudaStreamSynchronize(m_stream_main));
    checkCudaErrors(cudaMemcpy(&h_survivor_count, d_survivor_count, sizeof(int), cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaMemcpy(&h_u_real, d_global_upper_bound, sizeof(float), cudaMemcpyDeviceToHost));

    int num_survivors = h_survivor_count;
    u_real = h_u_real;

    // Early exit
    float diff = u_real - l_real;
    if (diff < 0.0f && fabsf(diff) < 1e-6f) diff = 0.0f;
    if (diff / m_dA <= m_tolerance)
    {
        m_final_hd_lower = l_real;
        m_final_hd_upper = u_real;
        return;
    }

    // --- Step 4: Main iteration loop ---
    while ((u_real - l_real) / m_dA > m_tolerance)
    {
        if (num_survivors == 0) break;

        // 4.1 Check available memory
        long long available = (long long)m_max_queue_size - (long long)num_survivors;
        if (available < 3)
        {
            outOfMemory = true;
            std::cerr << "Warning: GPU memory full!" << std::endl;
            break;
        }

        dim3 blocks_gen((num_survivors + BLOK_DIM - 1) / BLOK_DIM);

        // 4.2 Find top-K threshold via radix sort on upper bounds
        int max_can_subdivide = std::min((int)(available / 3), num_survivors);

        float* d_threshold_ptr = nullptr;
        if (max_can_subdivide > 0 && max_can_subdivide < num_survivors)
        {
            checkCudaErrors(cudaMemcpyAsync(d_uppers_temp, d_survivor_uppers,
                num_survivors * sizeof(float), cudaMemcpyDeviceToDevice, m_stream_main));
            cub::DoubleBuffer<float> keys_f(d_uppers_temp, d_uppers_sort_alt);
            checkCudaErrors(cub::DeviceRadixSort::SortKeys(d_cub_temp_storage, cub_temp_storage_bytes,
                keys_f, num_survivors, 0, sizeof(float) * 8, m_stream_main));
            d_threshold_ptr = keys_f.Current() + (max_can_subdivide - 1);
        }
        else if (max_can_subdivide == num_survivors)
        {
            d_threshold_ptr = d_special_floats;      // FLT_MAX -> all active
        }
        else
        {
            d_threshold_ptr = d_special_floats + 1;  // -FLT_MAX -> all deferred
        }

        // 4.3 Generate composite keys and count active items
        checkCudaErrors(cudaMemsetAsync(d_counters, 0, 2 * sizeof(int), m_stream_main));
        kernel_generate_less_keys<<<blocks_gen, BLOK_DIM, 0, m_stream_main>>>(
            num_survivors, d_soa_buffer_2, d_survivor_uppers, d_threshold_ptr,
            m_scene_min_box, m_scene_extent_inv, d_combined_keys, d_indices, d_counters
        );

        // 4.4 Sort by composite key
        cub::DoubleBuffer<uint32_t> keys_u(d_combined_keys, d_combined_keys_alt);
        cub::DoubleBuffer<int>      vals_i(d_indices, d_indices_alt);
        checkCudaErrors(cub::DeviceRadixSort::SortPairs(d_cub_temp_storage, cub_temp_storage_bytes,
            keys_u, vals_i, num_survivors, 0, sizeof(uint32_t) * 8, m_stream_main));

        // 4.5 Permute SoA according to sorted order
        kernel_permute_fused<<<blocks_gen, BLOK_DIM, 0, m_stream_main>>>(
            d_soa_buffer_2, d_soa_buffer_1, vals_i.Current(), num_survivors
        );
        checkCudaErrors(cudaEventRecord(m_event_permute_done, m_stream_main));

        // 4.6 Tri-stream subdivision (blind launch on separate streams)
        checkCudaErrors(cudaMemsetAsync(d_triangle_count_out, 0, sizeof(int), m_stream_main));

        // Midpoint stream
        checkCudaErrors(cudaStreamWaitEvent(m_stream_midpoint, m_event_permute_done, 0));
        HausdorffQuery::kernel_subdivide_midpoint_blind<<<blocks_gen, BLOK_DIM, 0, m_stream_midpoint>>>(
            d_soa_buffer_1, d_counters, num_survivors, m_max_queue_size,
            d_bvhB, d_verticesB_soa, m_deepB, d_soa_buffer_2, d_global_lower_bound_sq
        );
        checkCudaErrors(cudaEventRecord(m_event_mid_done, m_stream_midpoint));

        // Longest-edge stream
        checkCudaErrors(cudaStreamWaitEvent(m_stream_longest, m_event_permute_done, 0));
        HausdorffQuery::kernel_subdivide_longest_blind<<<blocks_gen, BLOK_DIM, 0, m_stream_longest>>>(
            d_soa_buffer_1, d_counters, num_survivors, m_max_queue_size,
            d_bvhB, d_verticesB_soa, m_deepB, d_soa_buffer_2, d_global_lower_bound_sq
        );
        checkCudaErrors(cudaEventRecord(m_event_long_done, m_stream_longest));

        // Passthrough (deferred triangles, on main stream)
        kernel_passthrough_blind<<<blocks_gen, BLOK_DIM, 0, m_stream_main>>>(
            d_soa_buffer_1, d_counters, num_survivors, m_max_queue_size,
            d_soa_buffer_2, d_triangle_count_out
        );

        // Synchronize subdivision streams
        checkCudaErrors(cudaStreamWaitEvent(m_stream_main, m_event_mid_done, 0));
        checkCudaErrors(cudaStreamWaitEvent(m_stream_main, m_event_long_done, 0));

        // 4.7 Cull survivors and update global bounds
        checkCudaErrors(cudaMemsetAsync(d_survivor_count, 0, sizeof(int), m_stream_main));
        checkCudaErrors(cudaMemcpyAsync(d_global_upper_bound, &zero, sizeof(float), cudaMemcpyHostToDevice, m_stream_main));

        int max_output = num_survivors * 4;
        dim3 blocks_cull((max_output + BLOK_DIM - 1) / BLOK_DIM);

        HausdorffQuery::kernel_cull_and_updateUpperBound_Ptr_WithMode<<<blocks_cull, BLOK_DIM, 0, m_stream_main>>>(
            d_soa_buffer_2, d_triangle_count_out, d_global_lower_bound_sq,
            d_verticesB_soa, d_neighborsB,
            d_soa_buffer_1, d_survivor_count, d_global_upper_bound,
            d_survivor_uppers, d_bvhB, m_deepB, nullptr
        );
        checkCudaErrors(cudaGetLastError());

        std::swap(d_soa_buffer_1, d_soa_buffer_2);

        // 4.8 Read back convergence data (synchronous)
        checkCudaErrors(cudaStreamSynchronize(m_stream_main));
        checkCudaErrors(cudaMemcpy(&h_survivor_count, d_survivor_count,        sizeof(int),   cudaMemcpyDeviceToHost));
        checkCudaErrors(cudaMemcpy(&h_l_sq,           d_global_lower_bound_sq, sizeof(float), cudaMemcpyDeviceToHost));
        checkCudaErrors(cudaMemcpy(&h_u_real,         d_global_upper_bound,    sizeof(float), cudaMemcpyDeviceToHost));

        num_survivors = h_survivor_count;
        l_sq   = h_l_sq;
        l_real = sqrtf(l_sq);
        u_real = h_u_real;
        if (u_real < l_real) u_real = l_real;

        ++m_total_iterations;

#ifdef DEBUG
        std::cout << "Iter " << m_total_iterations
                  << ": survivors=" << num_survivors
                  << ", gap=" << (u_real - l_real) / m_dA << std::endl;
#endif
    }

    // --- Step 5: Finalize ---
    if (num_survivors == 0)
    {
        m_final_hd_lower = l_real;
        m_final_hd_upper = l_real;
    }
    else
    {
        m_final_hd_lower = l_real;
        m_final_hd_upper = (u_real < l_real) ? l_real : u_real;
    }
    m_normal_diff = (m_final_hd_upper - m_final_hd_lower) / m_dA;
}

