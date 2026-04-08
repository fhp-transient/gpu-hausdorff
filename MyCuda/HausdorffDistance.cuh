#pragma once

#include "Type.cuh"
#include "device_launch_parameters.h"
#include "utils.cuh"

struct float3;
struct g_box;

namespace HausdorffQuery
{
    __global__ void kernel_calculate_distances_and_reduce(
        const float3* verticesA,
        int num_verticesA,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        int* out_tri_indices,
        float* d_global_max_dist_sq
    );

    __global__ void kernel_prepare_initial_queue_soa(
        const float3* verticesA,
        const uint3* trianglesA_indexed,
        const int* all_vertex_tri_indices,
        int num_triangles,
        TriangleWorkQueueSoA out_work_queue
    );

    __global__ void kernel_subdivide_and_updateLowerBound(
        TriangleWorkQueueSoA survivor_queue,
        int num_survivors,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output_queue,
        int* d_num_output_triangles_atomic,
        float* d_global_lower_bound_sq
    );

    __global__ void kernel_subdivide_longest_edge_4x(
        TriangleWorkQueueSoA survivor_queue,
        int num_survivors,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output_queue,
        int* d_num_output_triangles_atomic,
        float* d_global_lower_bound_sq);

    __global__ void kernel_subdivide_and_updateLowerBound_2(
        TriangleWorkQueueSoA survivor_queue,
        int num_survivors,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output_queue,
        int* d_num_output_triangles_atomic,
        float* d_global_lower_bound_sq
    );

    __device__ __forceinline__
    float ub_fast_u1u2(const HausdorffTriangle& T);

    __global__ void kernel_subdivide_and_updateLowerBound(
        TriangleWorkQueueSoA survivor_queue,
        int num_survivors,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output_queue,
        int* d_num_output_triangles_atomic,
        float* d_global_lower_bound_sq,
        float old_lower_bound_sq
    );

    __global__ void kernel_cull_and_updateUpperBound_Ptr(
        TriangleWorkQueueSoA input_queue,
        int* d_num_triangles_in_ptr,
        const float* d_global_lower_bound_sq_ptr,
        MeshVerticesSoA verticesB,
        const int* neighborsB,
        TriangleWorkQueueSoA survivor_queue,
        int* d_survivor_count,
        float* d_global_upper_bound);

    __global__ void kernel_calculate_initial_tight_bounds_soa(
        TriangleWorkQueueSoA input_queue,
        int num_triangles,
        MeshVerticesSoA verticesB_soa,
        const int* __restrict__ neighborsB,
        float global_lower_bound_sq,
        float* out_upper_bounds);

    __device__ float calculate_upper_bound_tight_mode(
        const HausdorffTriangle& T,
        MeshVerticesSoA verticesB,
        const int* __restrict__ neighborsB,
        float global_lower_bound_sq,
        bool& out_is_exact
    );

    __global__ void kernel_subdivide_midpoint_blind(
        TriangleWorkQueueSoA input,
        const int* __restrict__ d_counters,
        int num_survivors,
        int max_queue_size,
        const g_box* __restrict__ bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output,
        float* d_global_lower_bound_sq
    );

    __global__ void kernel_subdivide_longest_blind(
        TriangleWorkQueueSoA input,
        const int* __restrict__ d_counters, // [0]: total_active, [1]: count_mid
        int num_survivors,
        int max_queue_size, // Used for OOM protection.
        const g_box* __restrict__ bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output,
        float* d_global_lower_bound_sq
    );

    __global__ void kernel_cull_and_updateUpperBound_Ptr_WithMode(
        TriangleWorkQueueSoA input_queue,
        const int* __restrict__ d_num_triangles_in_ptr, // [Ptr] Input count from previous kernel
        const float* __restrict__ d_global_lower_bound_sq_ptr, // [Ptr] Global lower bound
        MeshVerticesSoA verticesB,
        const int* __restrict__ neighborsB,
        TriangleWorkQueueSoA survivor_queue,
        int* d_survivor_count, // [Atomic] Output counter
        float* d_global_upper_bound, // [Atomic] Update global max
        float* d_out_uppers, // [Output] Upper bounds for priority sorting
        const g_box* bvhB, // Kept for signature compatibility
        int deepB, // Kept for signature compatibility
        const bool* __restrict__ d_stop_flag
    );

    __device__ float try_robust_curved_optimization_v4(
        const HausdorffTriangle& T,
        MeshVerticesSoA verticesB,
        const int* __restrict__ neighborsB);

    __device__ float try_robust_curved_optimization_v7(
        const HausdorffTriangle& T,
        MeshVerticesSoA verticesB,
        const int* __restrict__ neighborsB);

    __global__ void kernel_subdivide_hybrid_4x(
        TriangleWorkQueueSoA input_queue,
        int start_offset,
        int num_items,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output_queue,
        int write_offset_start,
        float* d_global_lower_bound_sq);

    __global__ void kernel_subdivide_unified(
        int num_items,
        int max_queue_size,
        const int* __restrict__ d_counters, // [0]: Total Active Candidates, [1]: Active Midpoint Candidates
        TriangleWorkQueueSoA input,
        const g_box* __restrict__ bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output,
        float* d_global_lower_bound_sq,
        const bool* __restrict__ d_stop_flag
    );

    __device__ __forceinline__ float tri_quality_area2_over_emax2(float3 p0, float3 p1, float3 p2)
    {
        float3 e01 = p1 - p0;
        float3 e12 = p2 - p1;
        float3 e20 = p0 - p2;

        float l01 = dot(e01, e01);
        float l12 = dot(e12, e12);
        float l20 = dot(e20, e20);
        float emax2 = fmaxf(l01, fmaxf(l12, l20));

        // Reject degenerate triangles before computing the area proxy.
        if (emax2 < 1e-20f) return 0.0f;

        float3 n = cross(e01, e20);

        // norm3df is more numerically stable than sqrtf(dot(n, n)).
        float area2 = norm3df(n.x, n.y, n.z);
        return area2 / emax2;
    }

    __device__ __forceinline__ SubdivMode choose_mode_fast_inline(const HausdorffTriangle& T)
    {
        return (tri_quality_area2_over_emax2(T.p0, T.p1, T.p2) < THIN_Q) ? SUBDIV_LONGEST4X : SUBDIV_MIDPOINT;
    }

    __device__ __forceinline__ SubdivMode choose_mode_fast_inline(const float3 p0, const float3 p1, const float3 p2)
    {
        return (tri_quality_area2_over_emax2(p0, p1, p2) < THIN_Q) ? SUBDIV_LONGEST4X : SUBDIV_MIDPOINT;
    }

    __global__ void kernel_subdivide_unified_final(
        int num_items,
        int max_queue_size,
        const int* __restrict__ d_counters,
        TriangleWorkQueueSoA input,
        const g_box* __restrict__ bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output,
        float* d_global_lower_bound_sq,
        const bool* __restrict__ d_stop_flag,
        int* d_total_output_count
    );
}
