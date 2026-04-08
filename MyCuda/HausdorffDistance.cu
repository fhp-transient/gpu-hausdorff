#include "HausdorffDistance.cuh"

#include "ComputationManager.cuh"
#include "Type.cuh"
#include "utils.cuh"

__device__ __forceinline__ float3 sub3(const float3& a, const float3& b)
{
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float dot3(const float3& a, const float3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float dot_fma(const float3& a, const float3& b)
{
    return __fmaf_rn(a.x, b.x, __fmaf_rn(a.y, b.y, a.z * b.z));
}

__device__ __forceinline__ float3 cross3(const float3& a, const float3& b)
{
    return make_float3(
        __fmaf_rn(a.y, b.z, -a.z * b.y),
        __fmaf_rn(a.z, b.x, -a.x * b.z),
        __fmaf_rn(a.x, b.y, -a.y * b.x)
    );
}

__device__ __forceinline__ float len3(const float3& v) { return sqrtf(dot3(v, v)); }
__device__ __forceinline__ float max3(float a, float b, float c) { return fmaxf(a, fmaxf(b, c)); }
__device__ __forceinline__ float min3(float a, float b, float c) { return fminf(a, fminf(b, c)); }

/** @brief Return the squared length of a float3 vector. */
__device__ __forceinline__ float lengthSq(const float3& v)
{
    return dot_fma(v, v);
}

__device__ __forceinline__ float3 make_float3_fma(float s, const float3& v, const float3& w)
{
    return make_float3(
        __fmaf_rn(s, v.x, w.x),
        __fmaf_rn(s, v.y, w.y),
        __fmaf_rn(s, v.z, w.z)
    );
}

__device__ __forceinline__ float3 fetch_vertex_soa(MeshVerticesSoA mesh, int idx)
{
    return make_float3(
        __ldg(&mesh.x[idx]),
        __ldg(&mesh.y[idx]),
        __ldg(&mesh.z[idx])
    );
}

__device__ __forceinline__ float clamp_custom(float x, float a, float b)
{
    return fmaxf(a, fminf(b, x));
}


// Projection helpers


// Return the normalized edge projection parameter t for a point.
__device__ __forceinline__ float project_edge(float3 vertex, float3 edge, float3 point)
{
    float length_sq = dot_fma(edge, edge);


    if (length_sq < 1e-20f) return 0.0f;

    float3 point_vec = point - vertex;
    return dot_fma(point_vec, edge) / length_sq;
}

// Project a point onto a plane defined by a point and a normal.
__device__ __forceinline__ float3 project_plane(float3 vertex, float3 normal, float3 point)
{
    float len_sq = dot(normal, normal);
    if (len_sq < 1e-20f) return point;
    float inv_len = rsqrtf(len_sq);
    float3 unit_normal = normal * inv_len;
    float dist = dot(point - vertex, unit_normal);
    return point - (unit_normal * dist);
}

// Evaluate a point along an edge parameterized by t.
__device__ __forceinline__ float3 point_at(float3 vertex, float3 edge, float t)
{
    return make_float3(
        __fmaf_rn(edge.x, t, vertex.x),
        __fmaf_rn(edge.y, t, vertex.y),
        __fmaf_rn(edge.z, t, vertex.z)
    );
}

// Test whether the query lies on or below the oriented edge plane.
__device__ __forceinline__ bool is_not_above(float3 vertex, float3 edge, float3 normal, float3 point)
{
    float3 edge_normal = cross(normal, edge);
    return dot(edge_normal, point - vertex) <= 0;
}

__device__ __forceinline__ bool in_range(float a)
{
    return (a <= 1.0f && a >= 0.0f);
}

struct LocalFrame
{
    float3 origin;
    float3 axis_x;
    float3 axis_y;
    float3 axis_z;

    __device__ __forceinline__ void init(float3 p0, float3 p1, float3 p2)
    {
        origin = p0;
        // Build the x-axis from edge p0 -> p1.

        float3 e01 = p1 - p0;
        float len_x = sqrtf(dot(e01, e01));

        if (len_x < 1e-20f)
        {
            axis_x = make_float3(1.0f, 0.0f, 0.0f);
            axis_y = make_float3(0.0f, 1.0f, 0.0f);
            axis_z = make_float3(0.0f, 0.0f, 1.0f);
            return;
        }
        axis_x = e01 * (1.0f / len_x);

        // Build the z-axis from the triangle normal.
        float3 e02 = p2 - p0;
        float3 n = cross3(axis_x, e02);
        float len_z = sqrtf(dot(n, n));

        if (len_z < 1e-20f)
        {
            axis_z = make_float3(0.0f, 0.0f, 1.0f);
            axis_y = make_float3(0.0f, 1.0f, 0.0f);
        }
        else
        {
            axis_z = n * (1.0f / len_z);
            // Complete the orthonormal basis with y = z x x.
            axis_y = cross3(axis_z, axis_x);
        }
    }

    // Convert a world-space point into the local frame.
    __device__ __forceinline__ float3 to_local(float3 p_world) const
    {
        float3 v = p_world - origin;
        return make_float3(
            dot(v, axis_x),
            dot(v, axis_y),
            dot(v, axis_z)
        );
    }
};


__device__ __forceinline__ float saturate_custom(float x)
{
    return fmaxf(0.0f, fminf(1.0f, x));
}


__device__ __forceinline__ float project_edge_local(const float3& vec_p, const float3& edge)
{
    float len_sq = dot_fma(edge, edge);
    if (len_sq < 1e-20f) return 0.0f;
    return dot_fma(vec_p, edge) / len_sq;
}


__device__ __forceinline__ bool is_not_above_local(const float3& edge, const float3& normal,
                                                   const float3& vec_p_on_edge_start)
{
    float3 edge_normal = cross(normal, edge);
    return dot_fma(edge_normal, vec_p_on_edge_start) <= 0.0f;
}

__device__ __forceinline__ float pointTriangleDistanceSq_gpu(
    const float3& p,
    const float3& v1,
    const float3& v2,
    const float3& v3)
{
    // Build query vectors relative to each triangle vertex.
    float3 pv1 = p - v1;
    float3 pv2 = p - v2;
    float3 pv3 = p - v3;

    // Precompute edge vectors once for the Voronoi-region tests.
    float3 e12 = v2 - v1;
    float3 e23 = v3 - v2;
    float3 e31 = v1 - v3;

    // Compute the supporting plane and edge projections.
    float3 normal = cross(e12, -e31);
    float uab = project_edge_local(pv1, e12);
    float uca = project_edge_local(pv3, e31);

    float3 diff_vec;

    // Resolve the closest feature region.
    if (uca > 1.0f && uab < 0.0f)
    {
        diff_vec = pv1;
    }
    else
    {
        float ubc = project_edge_local(pv2, e23);
        if (uab > 1.0f && ubc < 0.0f)
        {
            diff_vec = pv2;
        }
        else if (ubc > 1.0f && uca < 0.0f)
        {
            diff_vec = pv3;
        }
        else
        {
            if (in_range(uab) && is_not_above_local(e12, normal, pv1))
            {
                diff_vec = pv1 - e12 * uab;
            }
            else if (in_range(ubc) && is_not_above_local(e23, normal, pv2))
            {
                diff_vec = pv2 - e23 * ubc;
            }
            else if (in_range(uca) && is_not_above_local(e31, normal, pv3))
            {
                diff_vec = pv3 - e31 * uca;
            }
            else
            {
                // Use the nearest pivot vertex when projecting onto the face.
                float d1_sq = dot_fma(pv1, pv1);
                float d2_sq = dot_fma(pv2, pv2);
                float d3_sq = dot_fma(pv3, pv3);

                float3 best_pv;

                if (d1_sq < d2_sq && d1_sq < d3_sq) best_pv = pv1;
                else if (d2_sq < d3_sq) best_pv = pv2;
                else best_pv = pv3;

                float n_len_sq = dot_fma(normal, normal);

                if (n_len_sq < 1e-24f)
                {
                    // Degenerate faces fall back to a zero offset.
                    diff_vec = make_float3(0.0f, 0.0f, 0.0f);
                }
                else
                {
                    float k = dot_fma(best_pv, normal) / n_len_sq;
                    diff_vec = normal * k;
                }
            }
        }
    }

    return dot_fma(diff_vec, diff_vec) + 1e-30f;
}

__device__ __forceinline__ float3 closestPointOnTriangle(
    const float3& p,
    const float3& v1,
    const float3& v2,
    const float3& v3)
{
    // Express the query point relative to each triangle vertex.
    float3 pv1 = p - v1;
    float3 pv2 = p - v2;
    float3 pv3 = p - v3;

    // Precompute edge vectors once for region tests.
    float3 e12 = v2 - v1;
    float3 e23 = v3 - v2;
    float3 e31 = v1 - v3;

    // Build the supporting plane normal.
    float3 normal = cross(e12, -e31);

    // Project onto the relevant edge directions.
    float uab = project_edge_local(pv1, e12);
    float uca = project_edge_local(pv3, e31);

    // Resolve the closest feature and return its position.
    if (uca > 1.0f && uab < 0.0f)
    {
        return v1;
    }

    float ubc = project_edge_local(pv2, e23);

    if (uab > 1.0f && ubc < 0.0f)
    {
        return v2;
    }
    else if (ubc > 1.0f && uca < 0.0f)
    {
        return v3;
    }
    else
    {
        // Edge Regions
        // pv - (edge * t)
        if (in_range(uab) && is_not_above_local(e12, normal, pv1))
        {
            float3 diff = pv1 - e12 * uab;
            return p - diff;
        }
        else if (in_range(ubc) && is_not_above_local(e23, normal, pv2))
        {
            float3 diff = pv2 - e23 * ubc;
            return p - diff;
        }
        else if (in_range(uca) && is_not_above_local(e31, normal, pv3))
        {
            float3 diff = pv3 - e31 * uca;
            return p - diff;
        }
        else
        {
            // Face Region
            float d1_sq = dot_fma(pv1, pv1);
            float d2_sq = dot_fma(pv2, pv2);
            float d3_sq = dot_fma(pv3, pv3);

            float3 best_pv;
            // Pick the nearest vertex as the projection pivot.

            if (d1_sq < d2_sq && d1_sq < d3_sq) best_pv = pv1;
            else if (d2_sq < d3_sq) best_pv = pv2;
            else best_pv = pv3;

            float nn = dot_fma(normal, normal);
            if (nn < 1e-24f)
            {
                return p; // Degenerate triangle: the query point is already the best answer.
            }

            float k = dot_fma(best_pv, normal) / nn;
            float3 proj_vec = normal * k;
            return p - proj_vec;
        }
    }
}


/**
* @brief Compute the squared distance from a point to a specific triangle in mesh B.
*/
__device__ __forceinline__ float pointToSpecificTriangleDistanceSq(
    const float3& p,
    int tri_idx,
    MeshVerticesSoA verticesB_soa
)
{
    int base = tri_idx * 3;

    float3 v0 = fetch_vertex_soa(verticesB_soa, base + 0);
    float3 v1 = fetch_vertex_soa(verticesB_soa, base + 1);
    float3 v2 = fetch_vertex_soa(verticesB_soa, base + 2);

    return pointTriangleDistanceSq_gpu(p, v0, v1, v2);
}

// Return the squared distance from a point to an AABB.
__device__ __forceinline__ float distance_to_box_sq(const float3& p, const g_box& box)
{
    float cx = fmaxf(box._min.x, p.x);
    cx = fminf(box._max.x, cx);
    float dx = p.x - cx;

    float cy = fmaxf(box._min.y, p.y);
    cy = fminf(box._max.y, cy);
    float dy = p.y - cy;

    float cz = fmaxf(box._min.z, p.z);
    cz = fminf(box._max.z, cz);
    float dz = p.z - cz;

    return __fmaf_rn(dx, dx, __fmaf_rn(dy, dy, dz * dz));
}

// Compute the point-to-mesh distance with BVH traversal.
__device__ void pointToMeshDistanceSq(
    const float3& queryPoint,
    const g_box* bvhB,
    MeshVerticesSoA verticesB_soa,
    int deepB,
    float& min_dist_sq,
    int& out_closest_tri_idx
)
{
    min_dist_sq = FLT_MAX;
    out_closest_tri_idx = -1;


    int stack[STACK_SIZE];
    int* stackPtr = stack;
    *stackPtr++ = 0;


    int currentNodeIndex = 1;
    size_t leaf_start_index = 1 << (deepB - 1);

    while (currentNodeIndex != 0)
    {
        const g_box& node = bvhB[currentNodeIndex];

        if (distance_to_box_sq(queryPoint, node) > min_dist_sq)
        {
            currentNodeIndex = *--stackPtr;
            continue;
        }


        if (currentNodeIndex >= leaf_start_index)
        {
            int tri_idx = __float_as_int(node._min.w);
            int base = tri_idx * 3;


            float3 v0 = fetch_vertex_soa(verticesB_soa, base + 0);
            float3 v1 = fetch_vertex_soa(verticesB_soa, base + 1);
            float3 v2 = fetch_vertex_soa(verticesB_soa, base + 2);


            float dist_sq = pointTriangleDistanceSq_gpu(queryPoint, v0, v1, v2);


            if (dist_sq < min_dist_sq)
            {
                min_dist_sq = dist_sq;
                out_closest_tri_idx = tri_idx;
            }

            currentNodeIndex = *--stackPtr;
            continue;
        }


        int childL_idx = currentNodeIndex * 2;
        int childR_idx = currentNodeIndex * 2 + 1;

        float distL_sq = distance_to_box_sq(queryPoint, bvhB[childL_idx]);
        float distR_sq = distance_to_box_sq(queryPoint, bvhB[childR_idx]);


        if (distL_sq < distR_sq)
        {
            *stackPtr++ = childR_idx;
            currentNodeIndex = childL_idx;
        }
        else
        {
            *stackPtr++ = childL_idx;
            currentNodeIndex = childR_idx;
        }
    }
}

__device__ void pointToMeshDistanceSq_warm(
    const float3& queryPoint,
    const g_box* bvhB,
    MeshVerticesSoA verticesB_soa,
    int deepB,
    float& min_dist_sq,
    int& out_closest_tri_idx
)
{
    out_closest_tri_idx = -1;


    int stack[STACK_SIZE];
    int* stackPtr = stack;
    *stackPtr++ = 0;


    int currentNodeIndex = 1;
    size_t leaf_start_index = 1 << (deepB - 1);

    while (currentNodeIndex != 0)
    {
        const g_box& node = bvhB[currentNodeIndex];

        if (distance_to_box_sq(queryPoint, node) > min_dist_sq)
        {
            currentNodeIndex = *--stackPtr;
            continue;
        }


        if (currentNodeIndex >= leaf_start_index)
        {
            int tri_idx = __float_as_int(node._min.w);
            int base = tri_idx * 3;


            float3 v0 = fetch_vertex_soa(verticesB_soa, base + 0);
            float3 v1 = fetch_vertex_soa(verticesB_soa, base + 1);
            float3 v2 = fetch_vertex_soa(verticesB_soa, base + 2);


            float dist_sq = pointTriangleDistanceSq_gpu(queryPoint, v0, v1, v2);


            if (dist_sq < min_dist_sq)
            {
                min_dist_sq = dist_sq;
                out_closest_tri_idx = tri_idx;
            }

            currentNodeIndex = *--stackPtr;
            continue;
        }


        int childL_idx = currentNodeIndex * 2;
        int childR_idx = currentNodeIndex * 2 + 1;

        float distL_sq = distance_to_box_sq(queryPoint, bvhB[childL_idx]);
        float distR_sq = distance_to_box_sq(queryPoint, bvhB[childR_idx]);


        if (distL_sq < distR_sq)
        {
            *stackPtr++ = childR_idx;
            currentNodeIndex = childL_idx;
        }
        else
        {
            *stackPtr++ = childL_idx;
            currentNodeIndex = childR_idx;
        }
    }
}

__device__ __forceinline__ void coherentPointsToMeshDistanceSq(
    const float3& p0, const float3& p1, const float3& p2,
    const g_box* bvhB, MeshVerticesSoA verticesB_soa, int deepB,
    float& min_dist_sq_0, int& out_closest_tri_idx_0,
    float& min_dist_sq_1, int& out_closest_tri_idx_1,
    float& min_dist_sq_2, int& out_closest_tri_idx_2)
{
    min_dist_sq_0 = FLT_MAX;
    min_dist_sq_1 = FLT_MAX;
    min_dist_sq_2 = FLT_MAX;
    out_closest_tri_idx_0 = -1;
    out_closest_tri_idx_1 = -1;
    out_closest_tri_idx_2 = -1;

    // Pack the traversal stack as [mask (3 bits) | node index (29 bits)].
    int stack_packed[STACK_SIZE];
    int stackPtr = 0;

    const int leaf_start_index = 1 << (deepB - 1);


    int currentNodeIndex = 1;
    unsigned int currentMask = 0b111;

    // Depth-first traversal over the BVH using the packed stack above.
    while (true)
    {
        // No active query points remain for this node, so pop the next stack entry.

        if (currentMask == 0)
        {
            if (stackPtr == 0) break;

            stackPtr--;
            int packed = stack_packed[stackPtr];

            // Unpack the bitmask and node index from the stack entry.
            currentMask = (unsigned int)packed >> 29;
            currentNodeIndex = packed & 0x1FFFFFFF;
            continue;
        }


        // Leaf nodes evaluate distances directly against the referenced triangle.

        if (currentNodeIndex >= leaf_start_index)
        {
            const int tri_idx = currentNodeIndex - leaf_start_index;
            const int base_idx = tri_idx * 3;

            // SoA layout keeps the three leaf vertices coalesced.
            const float3 v0 = fetch_vertex_soa(verticesB_soa, base_idx + 0);
            const float3 v1 = fetch_vertex_soa(verticesB_soa, base_idx + 1);
            const float3 v2 = fetch_vertex_soa(verticesB_soa, base_idx + 2);

            // Evaluate only the query points still active in the current mask.
            if (currentMask & 0b001)
            {
                float dist_sq = pointTriangleDistanceSq_gpu(p0, v0, v1, v2);
                if (dist_sq < min_dist_sq_0)
                {
                    min_dist_sq_0 = dist_sq;
                    out_closest_tri_idx_0 = tri_idx;
                }
            }
            if (currentMask & 0b010)
            {
                float dist_sq = pointTriangleDistanceSq_gpu(p1, v0, v1, v2);
                if (dist_sq < min_dist_sq_1)
                {
                    min_dist_sq_1 = dist_sq;
                    out_closest_tri_idx_1 = tri_idx;
                }
            }
            if (currentMask & 0b100)
            {
                float dist_sq = pointTriangleDistanceSq_gpu(p2, v0, v1, v2);
                if (dist_sq < min_dist_sq_2)
                {
                    min_dist_sq_2 = dist_sq;
                    out_closest_tri_idx_2 = tri_idx;
                }
            }


            if (stackPtr == 0) break;
            stackPtr--;
            int packed = stack_packed[stackPtr];
            currentMask = (unsigned int)packed >> 29;
            currentNodeIndex = packed & 0x1FFFFFFF;
            continue;
        }


        // Case C:  (Internal Node Traversal)

        const int childL_idx = currentNodeIndex * 2;
        const int childR_idx = currentNodeIndex * 2 + 1;

        const g_box boxL = bvhB[childL_idx];
        const g_box boxR = bvhB[childR_idx];

        float distL_sq_sum = 0.0f;
        float distR_sq_sum = 0.0f;
        unsigned int maskL = 0; //  unsigned int
        unsigned int maskR = 0;

        // Track which query points still need to visit each child node.
        // Point 0
        if (currentMask & 0b001)
        {
            float dL = distance_to_box_sq(p0, boxL);
            if (dL < min_dist_sq_0)
            {
                maskL |= 0b001;
                distL_sq_sum += dL;
            }

            float dR = distance_to_box_sq(p0, boxR);
            if (dR < min_dist_sq_0)
            {
                maskR |= 0b001;
                distR_sq_sum += dR;
            }
        }
        // Point 1
        if (currentMask & 0b010)
        {
            float dL = distance_to_box_sq(p1, boxL);
            if (dL < min_dist_sq_1)
            {
                maskL |= 0b010;
                distL_sq_sum += dL;
            }

            float dR = distance_to_box_sq(p1, boxR);
            if (dR < min_dist_sq_1)
            {
                maskR |= 0b010;
                distR_sq_sum += dR;
            }
        }
        // Point 2
        if (currentMask & 0b100)
        {
            float dL = distance_to_box_sq(p2, boxL);
            if (dL < min_dist_sq_2)
            {
                maskL |= 0b100;
                distL_sq_sum += dL;
            }

            float dR = distance_to_box_sq(p2, boxR);
            if (dR < min_dist_sq_2)
            {
                maskR |= 0b100;
                distR_sq_sum += dR;
            }
        }

        bool traverseL = (maskL != 0);
        bool traverseR = (maskR != 0);


        // Traverse the nearer child first and pack the farther child onto the stack.

        if (traverseL && traverseR)
        {
            if (distL_sq_sum < distR_sq_sum)
            {
                // Push the farther child together with its active-point mask.
                stack_packed[stackPtr++] = (childR_idx & 0x1FFFFFFF) | (maskR << 29);

                // Continue with the nearer child immediately.
                currentNodeIndex = childL_idx;
                currentMask = maskL;
            }
            else
            {
                // Push Left
                stack_packed[stackPtr++] = (childL_idx & 0x1FFFFFFF) | (maskL << 29);

                // Traverse Right
                currentNodeIndex = childR_idx;
                currentMask = maskR;
            }
        }
        else if (traverseL)
        {
            currentNodeIndex = childL_idx;
            currentMask = maskL;
        }
        else if (traverseR)
        {
            currentNodeIndex = childR_idx;
            currentMask = maskR;
        }
        else
        {
            if (stackPtr == 0) break;
            stackPtr--;
            int packed = stack_packed[stackPtr];
            currentMask = (unsigned int)packed >> 29;
            currentNodeIndex = packed & 0x1FFFFFFF;
        }
    }
}


// Kernel Implementations


namespace HausdorffQuery
{
    __device__ __forceinline__ float2 project_2d_stable(float3 p, float3 n)
    {
        float ax = fabsf(n.x);
        float ay = fabsf(n.y);
        float az = fabsf(n.z);
        if (ax > ay && ax > az) return make_float2(p.y, p.z);
        if (ay > az) return make_float2(p.x, p.z);
        return make_float2(p.x, p.y);
    }


    __device__ __forceinline__ float cross_sign_2d(float2 a, float2 b, float2 c)
    {
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    }

    // 2D  (Strict Intersection)
    __device__ bool segments_intersect_2d(float2 a1, float2 a2, float2 b1, float2 b2)
    {
        // AABB
        if (fmaxf(a1.x, a2.x) < fminf(b1.x, b2.x) || fminf(a1.x, a2.x) > fmaxf(b1.x, b2.x) ||
            fmaxf(a1.y, a2.y) < fminf(b1.y, b2.y) || fminf(a1.y, a2.y) > fmaxf(b1.y, b2.y))
            return false;

        float c1 = cross_sign_2d(a1, a2, b1);
        float c2 = cross_sign_2d(a1, a2, b2);
        float c3 = cross_sign_2d(b1, b2, a1);
        float c4 = cross_sign_2d(b1, b2, a2);


        if (((c1 * c2) <= 0.0f) && ((c3 * c4) <= 0.0f)) return true;
        return false;
    }


    __device__ bool is_point_in_triangle_2d_robust(float2 p, float2 a, float2 b, float2 c)
    {
        float2 v0 = make_float2(c.x - a.x, c.y - a.y);
        float2 v1 = make_float2(b.x - a.x, b.y - a.y);
        float2 v2 = make_float2(p.x - a.x, p.y - a.y);

        float dot00 = v0.x * v0.x + v0.y * v0.y;
        float dot01 = v0.x * v1.x + v0.y * v1.y;
        float dot02 = v0.x * v2.x + v0.y * v2.y;
        float dot11 = v1.x * v1.x + v1.y * v1.y;
        float dot12 = v1.x * v2.x + v1.y * v2.y;

        float invDenom = 1.0f / (dot00 * dot11 - dot01 * dot01);
        float u = (dot11 * dot02 - dot01 * dot12) * invDenom;
        float v = (dot00 * dot12 - dot01 * dot02) * invDenom;

        //  epsilon
        return (u >= -1e-4f) && (v >= -1e-4f) && (u + v <= 1.0f + 1e-4f);
    }


    __device__ bool segment_intersects_triangle_2d(float2 seg_a, float2 seg_b, float2 t0, float2 t1, float2 t2)
    {
        if (is_point_in_triangle_2d_robust(seg_a, t0, t1, t2)) return true;
        if (is_point_in_triangle_2d_robust(seg_b, t0, t1, t2)) return true;


        if (segments_intersect_2d(seg_a, seg_b, t0, t1)) return true;
        if (segments_intersect_2d(seg_a, seg_b, t1, t2)) return true;
        if (segments_intersect_2d(seg_a, seg_b, t2, t0)) return true;

        return false;
    }

    /**
     * @brief  ( SoA )
     * @param vertices SoA
     * @param tri_idx
     * @return float3  0
     */
    __device__ __forceinline__ float3 get_face_normal_soa_direct(MeshVerticesSoA vertices, int tri_idx)
    {
        int base_idx = tri_idx * 3;


        float3 v0;
        v0.x = __ldg(&vertices.x[base_idx + 0]);
        v0.y = __ldg(&vertices.y[base_idx + 0]);
        v0.z = __ldg(&vertices.z[base_idx + 0]);


        float3 v1;
        v1.x = __ldg(&vertices.x[base_idx + 1]);
        v1.y = __ldg(&vertices.y[base_idx + 1]);
        v1.z = __ldg(&vertices.z[base_idx + 1]);


        float3 v2;
        v2.x = __ldg(&vertices.x[base_idx + 2]);
        v2.y = __ldg(&vertices.y[base_idx + 2]);
        v2.z = __ldg(&vertices.z[base_idx + 2]);


        float3 e1 = sub3(v1, v0);
        float3 e2 = sub3(v2, v0);

        // Build and normalize the face normal.
        float3 n = cross(e1, e2);


        float len_sq = dot3(n, n);
        if (len_sq > 1e-20f)
        {
            return n * rsqrtf(len_sq);
        }


        return make_float3(0.0f, 0.0f, 0.0f);
    }

    __device__ __forceinline__ float dist_sq_point_segment(float3 p, float3 a, float3 b)
    {
        float3 ab = sub3(b, a);
        float3 ap = sub3(p, a);
        float d1 = dot3(ab, ap);
        float d2 = dot3(ab, ab);
        float t = (d2 > 1e-12f) ? __saturatef(d1 / d2) : 0.0f;
        float3 closest = make_float3(a.x + ab.x * t, a.y + ab.y * t, a.z + ab.z * t);
        float3 diff = sub3(p, closest);
        return dot3(diff, diff);
    }


    __device__ __forceinline__ bool is_point_in_triangle_projected(
        float3 p, float3 a, float3 b, float3 c)
    {
        float3 v0 = sub3(b, a);
        float3 v1 = sub3(c, a);
        float3 v2 = sub3(p, a);

        float d00 = dot3(v0, v0);
        float d01 = dot3(v0, v1);
        float d11 = dot3(v1, v1);
        float d20 = dot3(v2, v0);
        float d21 = dot3(v2, v1);

        float denom = d00 * d11 - d01 * d01;
        if (fabsf(denom) < 1e-12f) return false;

        float invDenom = 1.0f / denom;
        float v = (d11 * d20 - d01 * d21) * invDenom;
        float w = (d00 * d21 - d01 * d20) * invDenom;
        float u = 1.0f - v - w;


        return (u >= -1e-6f && v >= -1e-6f && w >= -1e-6f);
    }


    __device__ __forceinline__ float3 project_point_to_plane(float3 p, float3 n, float d)
    {
        float dist = dot3(n, p) + d;
        return p - n * dist;
    }


    // Atomic Max for Float
    __device__ __forceinline__ void atomicMaxFloat(float* addr, float value)
    {
        if (value < 0.0f) return;

        unsigned int* addr_as_uint = (unsigned int*)addr;
        unsigned int old = *addr_as_uint;
        unsigned int assumed;

        do
        {
            assumed = old;
            float old_val = __uint_as_float(assumed);
            if (old_val >= value) return;
            old = atomicCAS(addr_as_uint, assumed, __float_as_uint(value));
        }
        while (assumed != old);
    }

    __device__ __forceinline__ int atomicAggInc(int* ctr, int val)
    {
        // Collect the active threads in the current warp.
        unsigned int mask = __activemask();

        // Compute the lane id inside the warp.
        int lane_id = threadIdx.x & 31;

        // Count how many active lanes precede the current one.
        int rank = __popc(mask & ((1U << lane_id) - 1));

        // Count all active lanes in the warp.
        int total_active = __popc(mask);

        // Select the first active lane as the warp leader.
        int leader = __ffs(mask) - 1;

        int warp_base = 0;

        // Reserve a contiguous output range once per active warp.
        if (lane_id == leader)
        {
            warp_base = atomicAdd(ctr, total_active * val);
        }

        // Broadcast the reserved base index to the warp.
        warp_base = __shfl_sync(mask, warp_base, leader);

        // Each active lane writes to its own compacted slot.
        return warp_base + rank * val;
    }

    __device__ __forceinline__ float warpReduceMax(float val)
    {
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        {
            val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
        }
        return val;
    }

    __global__ void kernel_calculate_distances_and_reduce(
        const float3* verticesA,
        int num_verticesA,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        int* out_tri_indices,
        float* d_global_max_dist_sq
    )
    {
        // Shared memory stores one partial maximum per warp.
        __shared__ float s_warp_max[32];

        int tid = threadIdx.x;
        int idx = tid + blockIdx.x * blockDim.x;
        int laneId = tid & 0x1f;
        int warpId = tid >> 5;

        float thread_max_sq = 0.0f;


        if (idx < num_verticesA)
        {
            float3 p = verticesA[idx];
            float min_dist_sq;
            int closest_tri_idx = -1;

            pointToMeshDistanceSq(p, bvhB, verticesB, deepB, min_dist_sq, closest_tri_idx);

            //  sqrtf(min_dist_sq)
            out_tri_indices[idx] = closest_tri_idx;

            thread_max_sq = min_dist_sq;
        }

        // Reduce one maximum per warp, then combine them at block scope.
        float val = thread_max_sq;
        val = warpReduceMax(val);

        if (laneId == 0)
        {
            s_warp_max[warpId] = val;
        }
        __syncthreads();

        if (warpId == 0)
        {
            int num_warps = blockDim.x / 32;
            //  blockDim < 1024laneId  num_warps 0
            val = (laneId < num_warps) ? s_warp_max[laneId] : 0.0f;

            val = warpReduceMax(val);


            //  Block
            if (laneId == 0 && val > 0.0f)
            {
                atomicMaxFloat(d_global_max_dist_sq, val);
            }
        }
    }

    __global__ void kernel_prepare_initial_queue_soa(
        const float3* verticesA,
        const uint3* trianglesA_indexed,
        const int* all_vertex_tri_indices,
        int num_triangles,
        TriangleWorkQueueSoA out_work_queue
    )
    {
        int tid = threadIdx.x + blockIdx.x * blockDim.x;
        if (tid >= num_triangles) return;

        uint3 indices = trianglesA_indexed[tid];

        float3 p0 = verticesA[indices.x];
        float3 p1 = verticesA[indices.y];
        float3 p2 = verticesA[indices.z];

        int trid0 = all_vertex_tri_indices[indices.x];
        int trid1 = all_vertex_tri_indices[indices.y];
        int trid2 = all_vertex_tri_indices[indices.z];


        out_work_queue.p0x[tid] = p0.x;
        out_work_queue.p0y[tid] = p0.y;
        out_work_queue.p0z[tid] = p0.z;
        out_work_queue.p1x[tid] = p1.x;
        out_work_queue.p1y[tid] = p1.y;
        out_work_queue.p1z[tid] = p1.z;
        out_work_queue.p2x[tid] = p2.x;
        out_work_queue.p2y[tid] = p2.y;
        out_work_queue.p2z[tid] = p2.z;


        out_work_queue.tri_idx0[tid] = trid0;
        out_work_queue.tri_idx1[tid] = trid1;
        out_work_queue.tri_idx2[tid] = trid2;
    }

    __global__ void kernel_subdivide_and_updateLowerBound_2(
        TriangleWorkQueueSoA survivor_queue,
        int num_survivors,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output_queue,
        int* d_num_output_triangles_atomic,
        float* d_global_lower_bound_sq
    )
    {
        __shared__ float s_warp_max[32];

        int tid = threadIdx.x;
        int idx = tid + blockIdx.x * blockDim.x;

        int laneId = tid & 0x1f;
        int warpId = tid >> 5;

        float thread_max_dist_sq = 0.0f;
        bool active = (idx < num_survivors);


        float3 out_p0[2], out_p1[2], out_p2[2];
        int out_idx0[2], out_idx1[2], out_idx2[2];
        int output_triangle_base_idx = 0;

        if (active)
        {
            float3 p0 = {survivor_queue.p0x[idx], survivor_queue.p0y[idx], survivor_queue.p0z[idx]};
            float3 p1 = {survivor_queue.p1x[idx], survivor_queue.p1y[idx], survivor_queue.p1z[idx]};
            float3 p2 = {survivor_queue.p2x[idx], survivor_queue.p2y[idx], survivor_queue.p2z[idx]};

            int tri_idx0 = survivor_queue.tri_idx0[idx];
            int tri_idx1 = survivor_queue.tri_idx1[idx];
            int tri_idx2 = survivor_queue.tri_idx2[idx];


            float3 e0 = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
            float3 e1 = make_float3(p2.x - p1.x, p2.y - p1.y, p2.z - p1.z);
            float3 e2 = make_float3(p0.x - p2.x, p0.y - p2.y, p0.z - p2.z);

            float l0 = dot(e0, e0);
            float l1 = dot(e1, e1);
            float l2 = dot(e2, e2);

            int split_edge = 0;
            float max_l = l0;
            if (l1 > max_l)
            {
                max_l = l1;
                split_edge = 1;
            }
            if (l2 > max_l)
            {
                max_l = l2;
                split_edge = 2;
            }


            float3 m;
            if (split_edge == 0) m = (p0 + p1) * 0.5f;
            else if (split_edge == 1) m = (p1 + p2) * 0.5f;
            else m = (p2 + p0) * 0.5f;

            float dist_m_sq;
            int tri_idx_m;
            pointToMeshDistanceSq(m, bvhB, verticesB, deepB, dist_m_sq, tri_idx_m);

            thread_max_dist_sq = dist_m_sq;


            if (split_edge == 0) // Splitting p0-p1
            {
                out_p0[0] = p0;
                out_p1[0] = m;
                out_p2[0] = p2;
                out_idx0[0] = tri_idx0;
                out_idx1[0] = tri_idx_m;
                out_idx2[0] = tri_idx2;

                out_p0[1] = m;
                out_p1[1] = p1;
                out_p2[1] = p2;
                out_idx0[1] = tri_idx_m;
                out_idx1[1] = tri_idx1;
                out_idx2[1] = tri_idx2;
            }
            else if (split_edge == 1) // Splitting p1-p2
            {
                out_p0[0] = p1;
                out_p1[0] = m;
                out_p2[0] = p0;
                out_idx0[0] = tri_idx1;
                out_idx1[0] = tri_idx_m;
                out_idx2[0] = tri_idx0;

                out_p0[1] = m;
                out_p1[1] = p2;
                out_p2[1] = p0;
                out_idx0[1] = tri_idx_m;
                out_idx1[1] = tri_idx2;
                out_idx2[1] = tri_idx0;
            }
            else // Splitting p2-p0
            {
                out_p0[0] = p2;
                out_p1[0] = m;
                out_p2[0] = p1;
                out_idx0[0] = tri_idx2;
                out_idx1[0] = tri_idx_m;
                out_idx2[0] = tri_idx1;

                out_p0[1] = m;
                out_p1[1] = p0;
                out_p2[1] = p1;
                out_idx0[1] = tri_idx_m;
                out_idx1[1] = tri_idx0;
                out_idx2[1] = tri_idx1;
            }

            output_triangle_base_idx = atomicAggInc(d_num_output_triangles_atomic, 2);
        }

        // --- Block  () ---
        float val = active ? thread_max_dist_sq : 0.0f;
        val = warpReduceMax(val);

        if (laneId == 0) s_warp_max[warpId] = val;
        __syncthreads();

        if (warpId == 0)
        {
            int num_warps = blockDim.x / WARP_SIZE;
            val = (laneId < num_warps) ? s_warp_max[laneId] : 0.0f;
            val = warpReduceMax(val);

            if (laneId == 0 && val > 0.0f)
            {
                atomicMaxFloat(d_global_lower_bound_sq, val);
            }
        }

        if (active)
        {
            for (int i = 0; i < 2; ++i)
            {
                int write_idx = output_triangle_base_idx + i;

                output_queue.p0x[write_idx] = out_p0[i].x;
                output_queue.p0y[write_idx] = out_p0[i].y;
                output_queue.p0z[write_idx] = out_p0[i].z;

                output_queue.p1x[write_idx] = out_p1[i].x;
                output_queue.p1y[write_idx] = out_p1[i].y;
                output_queue.p1z[write_idx] = out_p1[i].z;

                output_queue.p2x[write_idx] = out_p2[i].x;
                output_queue.p2y[write_idx] = out_p2[i].y;
                output_queue.p2z[write_idx] = out_p2[i].z;

                output_queue.tri_idx0[write_idx] = out_idx0[i];
                output_queue.tri_idx1[write_idx] = out_idx1[i];
                output_queue.tri_idx2[write_idx] = out_idx2[i];
            }
        }
    }


    __device__ __forceinline__
    void loadTriangle(int tri_idx, MeshVerticesSoA verticesB,
                      float3& A, float3& B, float3& C)
    {
        int base = tri_idx * 3;
        A = fetch_vertex_soa(verticesB, base + 0);
        B = fetch_vertex_soa(verticesB, base + 1);
        C = fetch_vertex_soa(verticesB, base + 2);
    }


    __device__ __forceinline__ float3 fma_point_vec(const float3& a, float s, const float3& b)
    {
        return make_float3(
            __fmaf_rn(s, b.x, a.x),
            __fmaf_rn(s, b.y, a.y),
            __fmaf_rn(s, b.z, a.z)
        );
    }


    __device__ __forceinline__ float3 fma_point_vec_vec(const float3& a, float s, const float3& b, float t,
                                                        const float3& c)
    {
        return make_float3(
            __fmaf_rn(t, c.x, __fmaf_rn(s, b.x, a.x)),
            __fmaf_rn(t, c.y, __fmaf_rn(s, b.y, a.y)),
            __fmaf_rn(t, c.z, __fmaf_rn(s, b.z, a.z))
        );
    }

    __device__ __forceinline__
    float ub_fast_u1u2(const HausdorffTriangle& T)
    {
        // Rewrite the triangle in a local frame anchored at p0.
        const float3 v1 = sub3(T.p1, T.p0); // p1 - p0 (Local p1)
        const float3 v2 = sub3(T.p2, T.p0); // p2 - p0 (Local p2)


        float l01_sq = dot_fma(v1, v1);
        float l20_sq = dot_fma(v2, v2);
        float3 e12_vec = sub3(v2, v1);
        float l12_sq = dot_fma(e12_vec, e12_vec);

        float max_edge_sq = fmaxf(l01_sq, fmaxf(l12_sq, l20_sq));


        if (max_edge_sq < 1e-24f) return fmaxf(T.dist0, fmaxf(T.dist1, T.dist2));


        // First upper bound: vertex-to-opposite-edge estimate.
        float L01 = sqrtf(l01_sq);
        float L12 = sqrtf(l12_sq);
        float L20 = sqrtf(l20_sq);
        float max_edge = sqrtf(max_edge_sq);

        float term0 = T.dist0 + fmaxf(L12, L20);
        float term1 = T.dist1 + fmaxf(L01, L20);
        float term2 = T.dist2 + fmaxf(L01, L12);
        float u1 = fminf(term0, fminf(term1, term2));


        // Second upper bound: circumradius estimate with an obtuse-triangle fast path.
        const float REL_EPS = 1e-6f * max_edge_sq;


        bool is_obtuse = (l01_sq + l12_sq < l20_sq - REL_EPS) ||
            (l12_sq + l20_sq < l01_sq - REL_EPS) ||
            (l20_sq + l01_sq < l12_sq - REL_EPS);

        float radius_added;
        if (is_obtuse)
        {
            radius_added = 0.5f * max_edge;
        }
        else
        {
            // Area = 0.5 * L01 * height
            // R = (L01 * L12 * L20) / (4 * Area)
            //   = (L01 * L12 * L20) / (2 * L01 * height)  <-- L01
            //   = (L12 * L20) / (2 * height)

            // Pick the longest edge as the base when deriving the circumradius.
            float base_len;
            float3 base_vec;
            float3 other_vec;

            if (l01_sq >= l12_sq && l01_sq >= l20_sq)
            {
                base_len = L01;
                base_vec = v1;
                other_vec = v2;
            }
            else if (l12_sq >= l20_sq)
            {
                base_len = L12;
                base_vec = e12_vec;
                other_vec = sub3(T.p0, T.p1);
            }
            else
            {
                base_len = L20;
                base_vec = v2; // p0 -> p2 (actually p2->p0 direction magnitude same)
                other_vec = v1;
            }

            // Height = |Cross(Base, Other)| / |Base|
            float3 cr = cross3(base_vec, other_vec);
            float double_area = sqrtf(dot_fma(cr, cr));


            if (double_area < 1e-20f * base_len)
            {
                radius_added = 0.5f * max_edge;
            }
            else
            {
                // height = double_area / base_len
                // R = prod_other / (2 * height)
                //   = prod_other / (2 * (double_area / base_len))
                //   = (prod_other * base_len) / (2 * double_area)

                // R = (L01 * L12 * L20) / (2 * double_area)


                float circumradius = (L01 * L12 * L20) / (2.0f * double_area);


                radius_added = fminf(circumradius, max_edge);
            }
        }

        float max_v_dist = fmaxf(T.dist0, fmaxf(T.dist1, T.dist2));
        float u2 = max_v_dist + radius_added;

        return fminf(u1, u2);
    }


    __device__ __forceinline__
    float ub_ha_min_three(const HausdorffTriangle& T,
                          MeshVerticesSoA verticesB,
                          float th2)
    {
        // Express the source triangle in a local frame anchored at p0.
        const float3 base_p = T.p0;


        const float3 P_loc[3] = {
            make_float3(0.0f, 0.0f, 0.0f),
            sub3(T.p1, base_p),
            sub3(T.p2, base_p)
        };


        float di2[3] = {T.dist0 * T.dist0, T.dist1 * T.dist1, T.dist2 * T.dist2};
        int tidx[3] = {T.tri_idx0, T.tri_idx1, T.tri_idx2};


        // Visit the lowest-distance candidates first to improve early pruning.
        int o0 = 0, o1 = 1, o2 = 2;
        if (di2[o1] < di2[o0])
        {
            int t = o0;
            o0 = o1;
            o1 = t;
        }
        if (di2[o2] < di2[o1])
        {
            int t = o1;
            o1 = o2;
            o2 = t;
        }
        if (di2[o1] < di2[o0])
        {
            int t = o0;
            o0 = o1;
            o1 = t;
        }

        float best_h2 = FLT_MAX;
        int processing_order[3] = {o0, o1, o2};


#pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            int oi = processing_order[k];

            //  h2  vertex-to-triangle
            float h2 = di2[oi];
            float gate = fminf(best_h2, th2);


            if (h2 >= gate)
            {
                best_h2 = fminf(best_h2, h2);
                continue;
            }

            const int tri = tidx[oi];


            //  pointTriangleDistanceSq_gpu  0
            int base_idx = tri * 3;
            float3 b0_abs = fetch_vertex_soa(verticesB, base_idx + 0);
            float3 b1_abs = fetch_vertex_soa(verticesB, base_idx + 1);
            float3 b2_abs = fetch_vertex_soa(verticesB, base_idx + 2);

            float3 b0_loc = sub3(b0_abs, base_p);
            float3 b1_loc = sub3(b1_abs, base_p);
            float3 b2_loc = sub3(b2_abs, base_p);


            int a_idx = (oi == 2) ? 0 : oi + 1;

            float q = pointTriangleDistanceSq_gpu(P_loc[a_idx], b0_loc, b1_loc, b2_loc);

            h2 = fmaxf(h2, q);
            gate = fminf(best_h2, th2);

            if (h2 >= gate)
            {
                best_h2 = fminf(best_h2, h2);
                continue;
            }


            int b_idx = (oi == 0) ? 2 : oi - 1;
            q = pointTriangleDistanceSq_gpu(P_loc[b_idx], b0_loc, b1_loc, b2_loc);

            h2 = fmaxf(h2, q);
            best_h2 = fminf(best_h2, h2);
        }

        return sqrtf(best_h2);
    }


    // Refine the case-2 upper bound with midpoint and centroid probes.


    __device__ __forceinline__
    float ub_u3_case2(const HausdorffTriangle& T,
                      MeshVerticesSoA verticesB,
                      float current_best2)
    {
        // Build a local frame around T.p0.

        const float3 base_p = T.p0;

        // Express T in a local frame with p0 at the origin.
        const float3 p1_loc = sub3(T.p1, base_p);
        const float3 p2_loc = sub3(T.p2, base_p);


        const float3 m0_loc = p1_loc * 0.5f;


        const float3 m1_loc = (p1_loc + p2_loc) * 0.5f;


        const float3 m2_loc = p2_loc * 0.5f;

        const float3 b_loc = (p1_loc + p2_loc) * 0.3333333f;


        const int S0 = T.tri_idx0, S1 = T.tri_idx1, S2 = T.tri_idx2;
        const float p0S0_sq = T.dist0 * T.dist0;
        const float p1S1_sq = T.dist1 * T.dist1;
        const float p2S2_sq = T.dist2 * T.dist2;

        // Evaluate distances in the local frame to avoid repeated translation work.
        auto dist_sq_local = [&](float3 p_local, int tri_idx) -> float
        {
            int base = tri_idx * 3;
            float3 A_abs = fetch_vertex_soa(verticesB, base + 0);
            float3 B_abs = fetch_vertex_soa(verticesB, base + 1);
            float3 C_abs = fetch_vertex_soa(verticesB, base + 2);

            float3 A_loc = sub3(A_abs, base_p);
            float3 B_loc = sub3(B_abs, base_p);
            float3 C_loc = sub3(C_abs, base_p);


            return pointTriangleDistanceSq_gpu(p_local, A_loc, B_loc, C_loc);
        };

        // Evaluate a source triangle against two edge midpoints and the centroid.
        auto h_Q_S = [&](float known_dist_sq,
                         const float3& b1_loc,
                         const float3& b2_loc,
                         int tri_idx) -> float
        {
            float h2 = known_dist_sq;


            float q = dist_sq_local(b1_loc, tri_idx);
            h2 = fmaxf(h2, q);
            if (h2 >= current_best2) return h2;


            q = dist_sq_local(b2_loc, tri_idx);
            h2 = fmaxf(h2, q);
            if (h2 >= current_best2) return h2;


            q = dist_sq_local(b_loc, tri_idx);
            h2 = fmaxf(h2, q);

            return h2;
        };


        float h1 = h_Q_S(p0S0_sq, m0_loc, m2_loc, S0);
        if (h1 >= current_best2) return sqrtf(h1);


        float h2 = h_Q_S(p1S1_sq, m1_loc, m0_loc, S1);
        if (h2 >= current_best2) return sqrtf(h2);


        float h3 = h_Q_S(p2S2_sq, m2_loc, m1_loc, S2);

        const float ue3_2 = fmaxf(h1, fmaxf(h2, h3));
        return sqrtf(ue3_2);
    }


    __device__ __forceinline__
    bool planeSegmentIntersect(const float3& n, const float3& pm,
                               const float3& A, const float3& B,
                               float3& X)
    {
        const float3 AB = sub3(B, A);
        const float denom = dot3(n, AB);
        if (fabsf(denom) < 1e-10f) return false;
        const float t = dot3(n, sub3(pm, A)) / denom;
        if (t < 0.f || t > 1.f) return false;
        X = make_float3(A.x + t * AB.x, A.y + t * AB.y, A.z + t * AB.z);
        return true;
    }


    __device__ __forceinline__
    float h_to_two_points(const float3& p0, const float3& p1, const float3& p2,
                          const float3& qA, const float3& qB,
                          float th2)
    {
        auto upd = [&](const float3& c, float& d2max)
        {
            const float3 da = sub3(c, qA);
            const float3 db = sub3(c, qB);
            const float d2 = fminf(dot3(da, da), dot3(db, db));
            d2max = fmaxf(d2max, d2);
        };

        float d2max = 0.f;

        upd(p0, d2max);
        if (d2max >= th2) return sqrtf(d2max);
        upd(p1, d2max);
        if (d2max >= th2) return sqrtf(d2max);
        upd(p2, d2max);
        if (d2max >= th2) return sqrtf(d2max);


        const float3 n = sub3(qB, qA);
        const float3 pm = make_float3((qA.x + qB.x) * 0.5f, (qA.y + qB.y) * 0.5f, (qA.z + qB.z) * 0.5f);

        float3 X;
        if (planeSegmentIntersect(n, pm, p0, p1, X))
        {
            upd(X, d2max);
            if (d2max >= th2) return sqrtf(d2max);
        }
        if (planeSegmentIntersect(n, pm, p1, p2, X))
        {
            upd(X, d2max);
            if (d2max >= th2) return sqrtf(d2max);
        }
        if (planeSegmentIntersect(n, pm, p2, p0, X))
        {
            upd(X, d2max);
            if (d2max >= th2) return sqrtf(d2max);
        }

        return sqrtf(d2max);
    }

    __device__ __forceinline__
    float ub_u4_skinny_bridge(const HausdorffTriangle& T,
                              MeshVerticesSoA verticesB,
                              float current_ub_sq)
    {
        // Build a local frame anchored at T.p0.
        const float3 base_p = T.p0;


        const float3 P_loc[3] = {
            make_float3(0.0f, 0.0f, 0.0f),
            sub3(T.p1, base_p),
            sub3(T.p2, base_p)
        };


        // Reconstruct the closest points on mesh B and express them in the local frame.
        float3 A, B, C;
        float3 q0_abs, q1_abs, q2_abs;

        loadTriangle(T.tri_idx0, verticesB, A, B, C);
        q0_abs = closestPointOnTriangle(T.p0, A, B, C);

        loadTriangle(T.tri_idx1, verticesB, A, B, C);
        q1_abs = closestPointOnTriangle(T.p1, A, B, C);

        loadTriangle(T.tri_idx2, verticesB, A, B, C);
        q2_abs = closestPointOnTriangle(T.p2, A, B, C);


        const float3 Q_loc[3] = {
            sub3(q0_abs, base_p),
            sub3(q1_abs, base_p),
            sub3(q2_abs, base_p)
        };


        // Focus the refinement on the shortest edge of the source triangle.

        float3 e0_vec = sub3(P_loc[2], P_loc[1]);
        float3 e1_vec = sub3(P_loc[0], P_loc[2]);
        float3 e2_vec = sub3(P_loc[1], P_loc[0]);

        float l0 = dot_fma(e0_vec, e0_vec);
        float l1 = dot_fma(e1_vec, e1_vec);
        float l2 = dot_fma(e2_vec, e2_vec);

        int sm_edge = 2;
        if (l0 < l1 && l0 < l2) sm_edge = 0;
        else if (l1 < l0 && l1 < l2) sm_edge = 1;

        float u4_final_sq = FLT_MAX;


#pragma unroll
        for (int a = 1; a <= 2; a++)
        {
            int idx1 = sm_edge;
            int idx2 = (sm_edge + a) % 3;

            float3 Q1 = Q_loc[idx1];
            float3 Q2 = Q_loc[idx2];


            float3 n = sub3(Q2, Q1);
            float len_n_sq = dot_fma(n, n);


            if (len_n_sq < 1e-12f) continue;

            // Build the midpoint of the local edge on mesh B.
            float3 mid = (Q1 + Q2) * 0.5f;

            // plane: n  (x - mid) = 0  =>  nx - nmid = 0
            // d_plane_val = n  mid
            float d_plane_val = dot_fma(n, mid);


            float u_vert_sq = 0.0f;

#pragma unroll
            for (int k = 0; k < 3; ++k)
            {
                float3 pk = P_loc[k];


                float dist_q1_sq = lengthSq(sub3(pk, Q1));
                float dist_q2_sq = lengthSq(sub3(pk, Q2));

                // Voronoi  ()
                float min_d = fminf(dist_q1_sq, dist_q2_sq);

                // Hausdorff
                u_vert_sq = fmaxf(u_vert_sq, min_d);
            }


            if (u_vert_sq >= current_ub_sq && u4_final_sq != FLT_MAX)
            {
                //  return u4  min
                //  u_vert_sq  continue
                continue;
            }

            float u_partial_sq = u_vert_sq;


#pragma unroll
            for (int b = 0; b < 3; b++)
            {
                float3 p_start = P_loc[(b + 1) % 3];
                float3 p_end = P_loc[(b + 2) % 3];


                // Plane: nx = d_plane_val
                // Line:  x = p_start + t * dir
                // Subst: n(p_start + t*dir) = d_plane_val
                //        np_start + t * (ndir) = d_plane_val
                //        t = (d_plane_val - np_start) / (ndir)

                float3 dir = sub3(p_end, p_start);
                float denom = dot_fma(n, dir);

                if (fabsf(denom) < 1e-12f) continue;

                float numer = d_plane_val - dot_fma(n, p_start);
                float t = numer / denom;

                if (t > 0.0f && t < 1.0f)
                {
                    float3 X_loc = make_float3_fma(t, dir, p_start);


                    float dist_inter_sq = lengthSq(sub3(X_loc, Q1));

                    u_partial_sq = fmaxf(u_partial_sq, dist_inter_sq);
                }
            }


            u4_final_sq = fminf(u4_final_sq, u_partial_sq);
        }

        if (u4_final_sq == FLT_MAX) return FLT_MAX;
        return sqrtf(u4_final_sq);
    }


    __device__ __forceinline__
    float ub_u3_case1_bisector(
        const HausdorffTriangle& T,
        MeshVerticesSoA verticesB,
        const int* __restrict__ neighborsB)
    {
        // Express the candidate pair in a local frame anchored at p0.
        const float3 base_p = T.p0;


        const int i0 = T.tri_idx0, i1 = T.tri_idx1, i2 = T.tri_idx2;
        bool c0 = (i0 == i1);
        bool c1 = (i1 == i2);

        int t1_idx = c0 ? i0 : (c1 ? i1 : i2);
        int t2_idx = c0 ? i2 : (c1 ? i0 : i1);
        int iso_idx = c0 ? 2 : (c1 ? 0 : 1);

        if (!c0 & !c1 & (i2 != i0)) return FLT_MAX;


        int base_idx = t1_idx * 3;
        int n0 = neighborsB[base_idx];
        int n1 = neighborsB[base_idx + 1];
        int n2 = neighborsB[base_idx + 2];
        if ((t2_idx != n0) & (t2_idx != n1) & (t2_idx != n2)) return FLT_MAX;


        // Localize both adjacent target triangles once before evaluating the bridge points.
        float3 t1_a_abs, t1_b_abs, t1_c_abs;
        float3 t2_a_abs, t2_b_abs, t2_c_abs;


        loadTriangle(t1_idx, verticesB, t1_a_abs, t1_b_abs, t1_c_abs);
        loadTriangle(t2_idx, verticesB, t2_a_abs, t2_b_abs, t2_c_abs);


        float3 t1_a = sub3(t1_a_abs, base_p);
        float3 t1_b = sub3(t1_b_abs, base_p);
        float3 t1_c = sub3(t1_c_abs, base_p);
        float3 t2_a = sub3(t2_a_abs, base_p);
        float3 t2_b = sub3(t2_b_abs, base_p);
        float3 t2_c = sub3(t2_c_abs, base_p);


        const float3 P_loc[3] = {
            make_float3(0.0f, 0.0f, 0.0f),
            sub3(T.p1, base_p),
            sub3(T.p2, base_p)
        };


        float3 n1_vec = cross3(sub3(t1_b, t1_a), sub3(t1_c, t1_a));
        float3 n2_vec = cross3(sub3(t2_b, t2_a), sub3(t2_c, t2_a));

        float len1_sq = dot3(n1_vec, n1_vec);
        float len2_sq = dot3(n2_vec, n2_vec);
        if (fminf(len1_sq, len2_sq) < 1e-12f) return FLT_MAX;

        float r1 = rsqrtf(len1_sq);
        float r2 = rsqrtf(len2_sq);


        float3 n_bi = {
            fmaf(n1_vec.x, r1, -n2_vec.x * r2),
            fmaf(n1_vec.y, r1, -n2_vec.y * r2),
            fmaf(n1_vec.z, r1, -n2_vec.z * r2)
        };


        // plane equation: n_bi  x + d_bi = 0
        // d = - (n1_unit  a1_loc - n2_unit  a2_loc) / (denom...) roughly derivation

        float d_bi = fmaf(-dot3(n1_vec, t1_a), r1, dot3(n2_vec, t2_a) * r2);


        float max_dist_sq = fmaxf(T.dist0 * T.dist0,
                                  fmaxf(T.dist1 * T.dist1, T.dist2 * T.dist2));

        const float3 P_iso = P_loc[iso_idx];


        float dist_iso = fmaf(n_bi.x, P_iso.x, fmaf(n_bi.y, P_iso.y, fmaf(n_bi.z, P_iso.z, d_bi)));

        const int idx1 = iso_idx == 2 ? 0 : iso_idx + 1;
        const int idx2 = iso_idx == 0 ? 2 : iso_idx - 1;
        const int target_indices[2] = {idx1, idx2};


#pragma unroll
        for (int k = 0; k < 2; ++k)
        {
            const float3 P_target = P_loc[target_indices[k]];


            float dist_target = fmaf(n_bi.x, P_target.x,
                                     fmaf(n_bi.y, P_target.y,
                                          fmaf(n_bi.z, P_target.z, d_bi)));

            float denom = dist_iso - dist_target;
            float t_calc;


            if (fabsf(denom) < 1e-10f)
            {
                t_calc = 0.5f;
            }
            else
            {
                t_calc = dist_iso / denom;
            }

            float t = ((dist_iso * dist_target <= 0.0f) &
                          (t_calc > 1e-6f) & (t_calc < 1.0f - 1e-6f))
                          ? t_calc
                          : 0.5f;

            //  P_eval ()
            float3 P_diff = sub3(P_target, P_iso);
            float3 P_eval_loc = {
                fmaf(t, P_diff.x, P_iso.x),
                fmaf(t, P_diff.y, P_iso.y),
                fmaf(t, P_diff.z, P_iso.z)
            };


            // Evaluate the reconstructed point against both localized target triangles.
            float d2_t1 = pointTriangleDistanceSq_gpu(P_eval_loc, t1_a, t1_b, t1_c);
            float d2_t2 = pointTriangleDistanceSq_gpu(P_eval_loc, t2_a, t2_b, t2_c);

            max_dist_sq = fmaxf(max_dist_sq, fmaxf(d2_t1, d2_t2));
        }

        return sqrtf(max_dist_sq);
    }

    __device__ float try_parallel_planar_optimization_v4(
        const HausdorffTriangle& T,
        MeshVerticesSoA verticesB,
        const int* __restrict__ neighborsB
    )
    {
        float max_dist = fmaxf(T.dist0, fmaxf(T.dist1, T.dist2));
        float min_dist = fminf(T.dist0, fminf(T.dist1, T.dist2));


        if (max_dist - min_dist > 0.05f * max_dist + 1e-7f)
            return -1.0f;


        float3 edgeA1 = sub3(T.p1, T.p0);
        float3 edgeA2 = sub3(T.p2, T.p0);
        float3 nA_raw = cross3(edgeA1, edgeA2);
        float len_sq_nA = dot3(nA_raw, nA_raw);
        if (len_sq_nA <= 1e-12f) return -1.0f;

        float3 nA = nA_raw * rsqrtf(len_sq_nA);
        float3 nB = get_face_normal_soa_direct(verticesB, T.tri_idx0);
        if (fabsf(dot3(nA, nB)) < PARALLEL_COS_THRESHOLD) return -1.0f;


        float3 edgeA3 = sub3(T.p2, T.p1);
        float max_edge_sq = fmaxf(dot3(edgeA1, edgeA1),
                                  fmaxf(dot3(edgeA2, edgeA2), dot3(edgeA3, edgeA3)));
        float layer_tolerance = fmaxf(1e-7f, 0.001f * sqrtf(max_edge_sq));

        float3 v0_B = fetch_vertex_soa(verticesB, T.tri_idx0 * 3);
        float plane_d = -dot3(nB, v0_B);


        float signed_h0 = dot3(nB, T.p0) + plane_d;
        float signed_h1 = dot3(nB, T.p1) + plane_d;
        float signed_h2 = dot3(nB, T.p2) + plane_d;

        if (fabsf(signed_h0 - signed_h1) > layer_tolerance ||
            fabsf(signed_h0 - signed_h2) > layer_tolerance)
            return -1.0f;

        float h0 = fabsf(signed_h0), h1 = fabsf(signed_h1), h2 = fabsf(signed_h2);

        float tol0 = fmaxf(1e-7f, 0.001f * h0);
        float tol1 = fmaxf(1e-7f, 0.001f * h1);
        float tol2 = fmaxf(1e-7f, 0.001f * h2);
        if (fabsf(T.dist0 - h0) > tol0 || fabsf(T.dist1 - h1) > tol1 || fabsf(T.dist2 - h2) > tol2)
            return -1.0f;


        float3 p_cen = (T.p0 + T.p1 + T.p2) * 0.333333f;
        float3 proj_cen = project_point_to_plane(p_cen, nB, plane_d);
        float3 proj_p0 = project_point_to_plane(T.p0, nB, plane_d);
        float3 proj_p1 = project_point_to_plane(T.p1, nB, plane_d);
        float3 proj_p2 = project_point_to_plane(T.p2, nB, plane_d);

        float2 ta_p0 = project_2d_stable(T.p0, nB);
        float2 ta_p1 = project_2d_stable(T.p1, nB);
        float2 ta_p2 = project_2d_stable(T.p2, nB);


        // Patch

        int patch_mask = 1;
        int patch_idx[4];
        patch_idx[0] = T.tri_idx0;

#pragma unroll
        for (int i = 0; i < 3; ++i)
        {
            int nbr_idx = neighborsB[T.tri_idx0 * 3 + i];
            patch_idx[1 + i] = nbr_idx;

            if (nbr_idx == -1) continue;

            float3 n_nbr = get_face_normal_soa_direct(verticesB, nbr_idx);
            if (fabsf(dot3(nB, n_nbr)) < PARALLEL_COS_THRESHOLD) continue;

            float3 v0 = fetch_vertex_soa(verticesB, nbr_idx * 3 + 0);
            float3 v1 = fetch_vertex_soa(verticesB, nbr_idx * 3 + 1);
            float3 v2 = fetch_vertex_soa(verticesB, nbr_idx * 3 + 2);

            if (fabsf(dot3(nB, v0) + plane_d) > layer_tolerance ||
                fabsf(dot3(nB, v1) + plane_d) > layer_tolerance ||
                fabsf(dot3(nB, v2) + plane_d) > layer_tolerance)
                continue;

            patch_mask |= (1 << (1 + i));
        }


        int found_mask = 0;

#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            if (!(patch_mask & (1 << i))) continue;

            int tri_idx = patch_idx[i];
            float3 v0 = fetch_vertex_soa(verticesB, tri_idx * 3 + 0);
            float3 v1 = fetch_vertex_soa(verticesB, tri_idx * 3 + 1);
            float3 v2 = fetch_vertex_soa(verticesB, tri_idx * 3 + 2);
            float3 v0_p = project_point_to_plane(v0, nB, plane_d);
            float3 v1_p = project_point_to_plane(v1, nB, plane_d);
            float3 v2_p = project_point_to_plane(v2, nB, plane_d);

            if (!(found_mask & 1) && is_point_in_triangle_projected(proj_cen, v0_p, v1_p, v2_p))
                found_mask |= 1;
            if (!(found_mask & 2) && is_point_in_triangle_projected(proj_p0, v0_p, v1_p, v2_p))
                found_mask |= 2;
            if (!(found_mask & 4) && is_point_in_triangle_projected(proj_p1, v0_p, v1_p, v2_p))
                found_mask |= 4;
            if (!(found_mask & 8) && is_point_in_triangle_projected(proj_p2, v0_p, v1_p, v2_p))
                found_mask |= 8;

            if (found_mask == 0xF) break;
        }

        if (found_mask != 0xF) return -1.0f;


        float min_boundary_dist_sq = FLT_MAX;

#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            if (!(patch_mask & (1 << i))) continue;

            int tri_idx = patch_idx[i];
            float3 v0 = fetch_vertex_soa(verticesB, tri_idx * 3 + 0);
            float3 v1 = fetch_vertex_soa(verticesB, tri_idx * 3 + 1);
            float3 v2 = fetch_vertex_soa(verticesB, tri_idx * 3 + 2);
            float3 v0_p = project_point_to_plane(v0, nB, plane_d);
            float3 v1_p = project_point_to_plane(v1, nB, plane_d);
            float3 v2_p = project_point_to_plane(v2, nB, plane_d);

#pragma unroll
            for (int k = 0; k < 3; ++k)
            {
                int nbr = neighborsB[tri_idx * 3 + k];

                bool is_boundary = (nbr == -1);
                if (!is_boundary)
                {
                    bool in_patch = false;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        if ((patch_mask & (1 << j)) && patch_idx[j] == nbr)
                        {
                            in_patch = true;
                            break;
                        }
                    }
                    is_boundary = !in_patch;
                }

                if (is_boundary)
                {
                    float3 e_s = (k == 0) ? v0_p : (k == 1) ? v1_p : v2_p;
                    float3 e_e = (k == 0) ? v1_p : (k == 1) ? v2_p : v0_p;

                    float2 e_s_2d = project_2d_stable(e_s, nB);
                    float2 e_e_2d = project_2d_stable(e_e, nB);
                    if (segment_intersects_triangle_2d(e_s_2d, e_e_2d, ta_p0, ta_p1, ta_p2))
                        return -1.0f;

                    min_boundary_dist_sq = fminf(min_boundary_dist_sq, dist_sq_point_segment(proj_cen, e_s, e_e));
                    min_boundary_dist_sq = fminf(min_boundary_dist_sq, dist_sq_point_segment(proj_p0, e_s, e_e));
                    min_boundary_dist_sq = fminf(min_boundary_dist_sq, dist_sq_point_segment(proj_p1, e_s, e_e));
                    min_boundary_dist_sq = fminf(min_boundary_dist_sq, dist_sq_point_segment(proj_p2, e_s, e_e));
                }
            }
        }

        if (min_boundary_dist_sq <= 1e-12f) return -1.0f;

        return fmaxf(h0, fmaxf(h1, h2));
    }

    __device__ float try_robust_curved_optimization_v7(
        const HausdorffTriangle& T,
        MeshVerticesSoA verticesB,
        const int* __restrict__ neighborsB)
    {
        int ref_idx = T.tri_idx0;
        float3 n_ref = get_face_normal_soa_direct(verticesB, ref_idx);
        float3 v_ref = fetch_vertex_soa(verticesB, ref_idx * 3);
        float plane_d = -dot3(n_ref, v_ref);


        float3 e0 = sub3(T.p1, T.p0);
        float3 e1 = sub3(T.p2, T.p1);
        float3 e2 = sub3(T.p0, T.p2);
        float L_sq = fmaxf(dot3(e0, e0), fmaxf(dot3(e1, e1), dot3(e2, e2)));
        float L = sqrtf(L_sq);


        float spike_tolerance = 0.02f * L;


        int targets[3];
        int num_targets = 0;
        targets[num_targets++] = T.tri_idx0;
        if (T.tri_idx1 != T.tri_idx0) targets[num_targets++] = T.tri_idx1;
        if (T.tri_idx2 != T.tri_idx0 && T.tri_idx2 != T.tri_idx1) targets[num_targets++] = T.tri_idx2;


        float min_cos_theta = 1.0f;
        float max_slab_deviation = 0.0f;

#pragma unroll
        for (int i = 0; i < 3; ++i)
        {
            if (i >= num_targets) break;
            int t_idx = targets[i];


            float3 n_curr = get_face_normal_soa_direct(verticesB, t_idx);
            float cos_theta = dot3(n_ref, n_curr);

            if (cos_theta < 0.9f) return -1.0f;
            min_cos_theta = fminf(min_cos_theta, cos_theta);


#pragma unroll
            for (int v = 0; v < 3; ++v)
            {
                float3 p = fetch_vertex_soa(verticesB, t_idx * 3 + v);
                float dist_to_plane = fabsf(dot3(n_ref, p) + plane_d);


                max_slab_deviation = fmaxf(max_slab_deviation, dist_to_plane);
            }


#pragma unroll
            for (int n = 0; n < 3; ++n)
            {
                int nbr = neighborsB[t_idx * 3 + n];
                if (nbr == -1) return -1.0f;

                float3 n_nbr = get_face_normal_soa_direct(verticesB, nbr);
                float cos_nbr = dot3(n_ref, n_nbr);
                if (cos_nbr < 0.866f) return -1.0f;
                min_cos_theta = fminf(min_cos_theta, cos_nbr);
            }
        }


        float h0 = fabsf(dot3(n_ref, T.p0) + plane_d);
        float h1 = fabsf(dot3(n_ref, T.p1) + plane_d);
        float h2 = fabsf(dot3(n_ref, T.p2) + plane_d);
        float max_planar_dist = fmaxf(h0, fmaxf(h1, h2));

        float sin_theta = sqrtf(1.0f - min_cos_theta * min_cos_theta);
        float tan_theta = sin_theta / min_cos_theta;
        float curvature_sagitta = L * tan_theta * 0.55f;

        // === 6.  (Spike Defense) ===
        // Reject cases where the slab deviation is too large for the local curvature model.

        if (max_slab_deviation > curvature_sagitta * 2.0f + spike_tolerance)
            return -1.0f;


        float final_ub = max_planar_dist + max_slab_deviation + curvature_sagitta;

        return final_ub;
    }

    __device__ float calculate_upper_bound_tight(
        const HausdorffTriangle& T,
        MeshVerticesSoA verticesB,
        const int* __restrict__ neighborsB,
        float global_lower_bound_sq,
        bool& out_is_exact)
    {
        out_is_exact = false;

        // --- Phase 0: Identity Check ---
        if (T.tri_idx0 == T.tri_idx1 && T.tri_idx1 == T.tri_idx2)
        {
            out_is_exact = true;
            return fmaxf(T.dist0, fmaxf(T.dist1, T.dist2));
        }

        // --- Phase 0.5: Parallel planar optimization ---
        float planar_dist = try_parallel_planar_optimization_v4(T, verticesB, neighborsB);
        if (planar_dist >= 0.0f)
        {
            out_is_exact = true;
            return planar_dist;
        }

        // --- Standard Bounds Calculation ---

        const float cull_threshold_sq = global_lower_bound_sq * EPS;
        float ub = ub_fast_u1u2(T);
        float ub2 = ub * ub;
        if (ub2 < cull_threshold_sq) return ub;

        const float ha = ub_ha_min_three(T, verticesB, ub2);
        if (ha < ub)
        {
            ub = ha;
            ub2 = ub * ub;
        }
        if (ub2 < cull_threshold_sq) return ub;

        const float u_bisect = ub_u3_case1_bisector(T, verticesB, neighborsB);
        float u3_result = u_bisect;
        if (u_bisect >= FLT_MAX) u3_result = ub_u3_case2(T, verticesB, ub2);
        if (u3_result < ub)
        {
            ub = u3_result;
            ub2 = ub * ub;
        }
        if (ub2 < cull_threshold_sq) return ub;

        const float u4 = ub_u4_skinny_bridge(T, verticesB, ub2);
        if (u4 < ub) ub = u4;

        return ub;
    }


    __device__ __forceinline__ bool is_connected(
        int a, int b,
        const int* __restrict__ neighborsB)
    {
        if (a == b) return true;


        int base_a = a * 3;
        int n0 = neighborsB[base_a];
        int n1 = neighborsB[base_a + 1];
        int n2 = neighborsB[base_a + 2];

        if (n0 == b || n1 == b || n2 == b) return true;


        auto check_neighbor = [&](int neighbor_id)
        {
            if (neighbor_id != -1)
            {
                int base_n = neighbor_id * 3;
                if (neighborsB[base_n] == b ||
                    neighborsB[base_n + 1] == b ||
                    neighborsB[base_n + 2] == b)
                    return true;
            }
            return false;
        };

        if (check_neighbor(n0)) return true;
        if (check_neighbor(n1)) return true;
        if (check_neighbor(n2)) return true;


        return false;
    }

    __device__ SubdivMode choose_mode_fast(const HausdorffTriangle& T)
    {
        float q = tri_quality_area2_over_emax2(T.p0, T.p1, T.p2);

        // Thin triangles use longest-edge subdivision; otherwise use midpoint subdivision.
        return (q < THIN_Q) ? SUBDIV_LONGEST4X : SUBDIV_MIDPOINT;
    }

    __device__ SubdivMode choose_mode_smart(const HausdorffTriangle& T)
    {
        float3 e01 = T.p1 - T.p0;
        float3 e12 = T.p2 - T.p1;
        float3 e20 = T.p0 - T.p2;

        float l01 = dot(e01, e01);
        float l12 = dot(e12, e12);
        float l20 = dot(e20, e20);


        float max_sq = l01;
        float other_sq_sum = l12 + l20;

        if (l12 > max_sq)
        {
            max_sq = l12;
            other_sq_sum = l01 + l20;
        }
        if (l20 > max_sq)
        {
            max_sq = l20;
            other_sq_sum = l01 + l12;
        }


        // Q = Area^2 / L_max^2.
        // Area^2 = |cross|^2
        float3 n = cross(e01, e20);
        float area2 = norm3df(n.x, n.y, n.z); // norm3df is basically dot(n,n) but safer
        float q = (max_sq < 1e-20f) ? 0.0f : (area2 / max_sq);


        bool is_obtuse = (max_sq > other_sq_sum + 1e-6f);

        if (is_obtuse)
        {
            if (q < 0.08f) return SUBDIV_LONGEST4X;
        }
        else
        {
            // Extremely thin acute triangles still use longest-edge subdivision.
            if (q < 1e-6) return SUBDIV_LONGEST4X;
        }


        return SUBDIV_MIDPOINT;
    }

    __device__ SubdivMode choose_mode(
        const HausdorffTriangle& T,
        const MeshVerticesSoA& verticesB)
    {
        int id0 = T.tri_idx0, id1 = T.tri_idx1, id2 = T.tri_idx2;
        if (id0 == id1 && id1 == id2) return SUBDIV_MIDPOINT;


        float3 n[3];
        int count = 0;
        n[count++] = get_face_normal_soa_direct(verticesB, id0);
        if (id1 != id0) n[count++] = get_face_normal_soa_direct(verticesB, id1);
        if (id2 != id0 && id2 != id1) n[count++] = get_face_normal_soa_direct(verticesB, id2);

        float min_cos = 1.0f;
        for (int i = 0; i < count; i++)
            for (int j = i + 1; j < count; j++)
                min_cos = fminf(min_cos, fabsf(dot(n[i], n[j])));

        if (min_cos < 0.7f) return SUBDIV_LONGEST4X;

        // Needle-like triangles are safer with longest-edge subdivision.
        float q = tri_quality_area2_over_emax2(T.p0, T.p1, T.p2);
        if (q < THIN_Q)
        {
            return SUBDIV_LONGEST4X;
        }

        return SUBDIV_MIDPOINT;
    }

    __device__ SubdivMode choose_mode_universal(
        const HausdorffTriangle& T,
        const MeshVerticesSoA& verticesB)
    {
        float q = tri_quality_area2_over_emax2(T.p0, T.p1, T.p2);
        if (q < THIN_Q) return SUBDIV_LONGEST4X;

        int id0 = T.tri_idx0, id1 = T.tri_idx1, id2 = T.tri_idx2;
        if (id0 == id1 && id1 == id2) return SUBDIV_MIDPOINT;


        float3 n[3];
        int count = 0;
        n[count++] = get_face_normal_soa_direct(verticesB, id0);
        if (id1 != id0)
        {
            n[count++] = get_face_normal_soa_direct(verticesB, id1);
        }
        if (id2 != id0 && id2 != id1)
        {
            n[count++] = get_face_normal_soa_direct(verticesB, id2);
        }

        float min_cos = 1.f;
#pragma unroll
        for (int i = 0; i < count; i++)
#pragma unroll
            for (int j = i + 1; j < count; j++)
                min_cos = fminf(min_cos, fabsf(dot(n[i], n[j])));


        const float COS_CREASE = 0.1f;
        if (min_cos < COS_CREASE) return SUBDIV_LONGEST4X;

        // 3)  MID cross_cnt>=2
        return SUBDIV_MIDPOINT;
    }

    __device__ SubdivMode choose_mode_universal_v8(
        const HausdorffTriangle& T,
        const MeshVerticesSoA& verticesB,
        const int* __restrict__ neighborsB)
    {
        // Thin or highly anisotropic triangles are handled by longest-edge subdivision first.
        // Otherwise inspect the boundary induced by the geometric longest edge.
        float3 e01 = T.p1 - T.p0;
        float l01 = dot(e01, e01);
        float3 e12 = T.p2 - T.p1;
        float l12 = dot(e12, e12);
        float3 e20 = T.p0 - T.p2;
        float l20 = dot(e20, e20);

        int id_a, id_b;

        // Determine endpoints of the longest edge
        if (l01 >= l12 && l01 >= l20)
        {
            id_a = T.tri_idx0;
            id_b = T.tri_idx1;
        }
        else if (l12 >= l01 && l12 >= l20)
        {
            id_a = T.tri_idx1;
            id_b = T.tri_idx2;
        }
        else
        {
            id_a = T.tri_idx2;
            id_b = T.tri_idx0;
        }

        // Identical closest faces imply a locally smooth patch.
        if (id_a == id_b) return SUBDIV_MIDPOINT;

        // Fetch one normal per endpoint face.
        float3 n_a = get_face_normal_soa_direct(verticesB, id_a);
        float3 n_b = get_face_normal_soa_direct(verticesB, id_b);

        // Use the cosine to detect sharp transitions.
        float cos_angle = fabsf(dot(n_a, n_b));

        // Route thin triangles across sharp features to longest-edge subdivision.
        float q = tri_quality_area2_over_emax2(T.p0, T.p1, T.p2);
        if (q < THIN_Q && cos_angle < 0.1f)
        {
            return SUBDIV_LONGEST4X;
        }

        // Default to Midpoint
        return SUBDIV_MIDPOINT;
    }


    __device__ SubdivMode choose_mode_paper_exact(
        const HausdorffTriangle& T,
        const MeshVerticesSoA& verticesB,
        const g_box* __restrict__ bvh_nodes,
        int deepB
    )
    {
        // Work from the geometric longest edge and validate the midpoint against the BVH.

        float3 e01 = T.p1 - T.p0;
        float l01 = dot(e01, e01);
        float3 e12 = T.p2 - T.p1;
        float l12 = dot(e12, e12);
        float3 e20 = T.p0 - T.p2;
        float l20 = dot(e20, e20);

        float3 p_u, p_v;
        int idx_u, idx_v;
        // float max_len_sq;

        if (l01 >= l12 && l01 >= l20)
        {
            p_u = T.p0;
            p_v = T.p1;
            idx_u = T.tri_idx0;
            idx_v = T.tri_idx1;
        }
        else if (l12 >= l01 && l12 >= l20)
        {
            p_u = T.p1;
            p_v = T.p2;
            idx_u = T.tri_idx1;
            idx_v = T.tri_idx2;
        }
        else
        {
            p_u = T.p2;
            p_v = T.p0;
            idx_u = T.tri_idx2;
            idx_v = T.tri_idx0;
        }


        // Evaluate both edge endpoints against their current closest triangles.
        float d2_u = pointToSpecificTriangleDistanceSq(p_u, idx_u, verticesB);
        float d2_v = pointToSpecificTriangleDistanceSq(p_v, idx_v, verticesB);


        float3 m = (p_u + p_v) * 0.5f;


        // Warm-start the midpoint query with the endpoint hints.


        // Step A: estimate the midpoint distance from the endpoint hints.
        float d2_m_hint_u = pointToSpecificTriangleDistanceSq(m, idx_u, verticesB);
        float d2_m_hint_v = pointToSpecificTriangleDistanceSq(m, idx_v, verticesB);

        // Step B: keep the better endpoint hint as the initial bound.
        float d2_m = d2_m_hint_u;
        int closest_tri_m_idx = idx_u;

        if (d2_m_hint_v < d2_m)
        {
            d2_m = d2_m_hint_v;
            closest_tri_m_idx = idx_v;
        }

        // Step C: refine the midpoint distance with a BVH walk.

        pointToMeshDistanceSq_warm(
            m,
            bvh_nodes,
            verticesB,
            deepB,
            d2_m,
            closest_tri_m_idx
        );


        const float eps = 1e-12f;
        if (d2_m >= d2_u - eps && d2_m >= d2_v - eps)
        {
            return SUBDIV_LONGEST4X;
        }

        return SUBDIV_MIDPOINT;
    }


    // Combine topological feature checks with the paper-style midpoint test.
    __device__ SubdivMode choose_mode_hybrid_ultimate(
        const HausdorffTriangle& T,
        const MeshVerticesSoA& verticesB,
        const g_box* __restrict__ bvh_nodes, // Used by the midpoint verification step.
        int deepB, // Used by the midpoint verification step.
        const int* __restrict__ neighborsB // Used by the feature-connectivity checks.
    )
    {
        float q = tri_quality_area2_over_emax2(T.p0, T.p1, T.p2);
        if (q < 1e-8f) return SUBDIV_LONGEST4X;


        float3 e01 = T.p1 - T.p0;
        float l01 = dot(e01, e01);
        float3 e12 = T.p2 - T.p1;
        float l12 = dot(e12, e12);
        float3 e20 = T.p0 - T.p2;
        float l20 = dot(e20, e20);

        int id_u, id_v;
        float3 p_u, p_v;
        if (l01 >= l12 && l01 >= l20)
        {
            id_u = T.tri_idx0;
            id_v = T.tri_idx1;
            p_u = T.p0;
            p_v = T.p1;
        }
        else if (l12 >= l01 && l12 >= l20)
        {
            id_u = T.tri_idx1;
            id_v = T.tri_idx2;
            p_u = T.p1;
            p_v = T.p2;
        }
        else
        {
            id_u = T.tri_idx2;
            id_v = T.tri_idx0;
            p_u = T.p2;
            p_v = T.p0;
        }


        if (id_u == id_v) return SUBDIV_MIDPOINT;


        // Prefer longest-edge subdivision across gaps and sharp creases.
        float3 n_u = get_face_normal_soa_direct(verticesB, id_u);
        float3 n_v = get_face_normal_soa_direct(verticesB, id_v);
        float cos_angle = fabsf(dot(n_u, n_v));

        // Parallel but disconnected faces indicate a likely gap.
        if (cos_angle > 0.99f)
        {
            if (!is_connected(id_u, id_v, neighborsB)) return SUBDIV_LONGEST4X;
        }

        // Sharp creases are also handled by longest-edge subdivision.
        const float COS_CREASE = 0.1f;
        if (cos_angle < COS_CREASE) return SUBDIV_LONGEST4X;


        float d2_u = pointToSpecificTriangleDistanceSq(p_u, id_u, verticesB);
        float d2_v = pointToSpecificTriangleDistanceSq(p_v, id_v, verticesB);

        float3 m = (p_u + p_v) * 0.5f;
        float d2_m_hint_u = pointToSpecificTriangleDistanceSq(m, id_u, verticesB);
        float d2_m_hint_v = pointToSpecificTriangleDistanceSq(m, id_v, verticesB);
        float d2_m = d2_m_hint_u;
        int closest_tri_m_idx = id_u;
        if (d2_m_hint_v < d2_m)
        {
            d2_m = d2_m_hint_v;
            closest_tri_m_idx = id_v;
        }

        pointToMeshDistanceSq_warm(m, bvh_nodes, verticesB, deepB, d2_m, closest_tri_m_idx);

        if (d2_m >= d2_u - 1e-12f && d2_m >= d2_v - 1e-12f)
        {
            return SUBDIV_LONGEST4X;
        }

        return SUBDIV_MIDPOINT;
    }


    __device__ float calculate_upper_bound_tight_mode(
        const HausdorffTriangle& T,
        MeshVerticesSoA verticesB,
        const int* __restrict__ neighborsB,
        float global_lower_bound_sq,
        bool& out_is_exact
    )
    {
        out_is_exact = false;

        // Phase 0: handle exact identity cases early.
        if (T.tri_idx0 == T.tri_idx1 && T.tri_idx1 == T.tri_idx2)
        {
            out_is_exact = true;
            return fmaxf(T.dist0, fmaxf(T.dist1, T.dist2));
        }

        // Standard bound refinement pipeline.
        const float cull_threshold_sq = global_lower_bound_sq * EPS;

        // 1. Fast vertex-based upper bound.
        float ub = ub_fast_u1u2(T);

        float ub2 = ub * ub;
        if (ub2 < cull_threshold_sq) return ub;

        // 2. Improve the bound with the face-area heuristic.
        const float ha = ub_ha_min_three(T, verticesB, ub2);
        if (ha < ub)
        {
            ub = ha;
            ub2 = ub * ub;
        }
        if (ub2 < cull_threshold_sq) return ub;

        // 3. Try the bisector-based refinement.
        const float u_bisect = ub_u3_case1_bisector(T, verticesB, neighborsB);
        float u3_result = u_bisect;
        if (u_bisect >= FLT_MAX) u3_result = ub_u3_case2(T, verticesB, ub2);
        if (u3_result < ub)
        {
            ub = u3_result;
            ub2 = ub * ub;
        }
        if (ub2 < cull_threshold_sq) return ub;

        // 4. Use the skinny-bridge refinement as a final fallback.
        const float u4 = ub_u4_skinny_bridge(T, verticesB, ub2);
        if (u4 < ub) ub = u4;
        return ub;
    }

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
    )
    {
        if (d_stop_flag && *d_stop_flag) return;
        // 1. Load input count (using Read-Only Cache)
        int num_triangles_in = __ldg(d_num_triangles_in_ptr);


        // In "Blind Launch" mode, we might launch more blocks than needed.
        // If the start index of this block is already beyond the task count,
        // exit immediately to save shared memory init and reduction overhead.
        int block_start_idx = blockIdx.x * blockDim.x;
        if (block_start_idx >= num_triangles_in) return;


        __shared__ float s_warp_max[32];

        int tid = threadIdx.x;
        int idx = block_start_idx + tid;
        int laneId = tid & 0x1f;
        int warpId = tid >> 5;

        // Load the current global lower bound.
        float global_lower_bound_sq = __ldg(d_global_lower_bound_sq_ptr);

        float u_final = 0.0f;
        bool survives = false;
        bool is_exact = false;

        // Hold the current triangle in registers.
        HausdorffTriangle T_in;

        if (idx < num_triangles_in)
        {
            // Read one source triangle from the SoA queue.
            T_in.p0.x = input_queue.p0x[idx];
            T_in.p0.y = input_queue.p0y[idx];
            T_in.p0.z = input_queue.p0z[idx];
            T_in.p1.x = input_queue.p1x[idx];
            T_in.p1.y = input_queue.p1y[idx];
            T_in.p1.z = input_queue.p1z[idx];
            T_in.p2.x = input_queue.p2x[idx];
            T_in.p2.y = input_queue.p2y[idx];
            T_in.p2.z = input_queue.p2z[idx];

            T_in.tri_idx0 = input_queue.tri_idx0[idx];
            T_in.tri_idx1 = input_queue.tri_idx1[idx];
            T_in.tri_idx2 = input_queue.tri_idx2[idx];

            // Recompute the per-vertex distances against their cached closest faces.
            T_in.dist0 = sqrtf(pointToSpecificTriangleDistanceSq(T_in.p0, T_in.tri_idx0, verticesB));
            T_in.dist1 = sqrtf(pointToSpecificTriangleDistanceSq(T_in.p1, T_in.tri_idx1, verticesB));
            T_in.dist2 = sqrtf(pointToSpecificTriangleDistanceSq(T_in.p2, T_in.tri_idx2, verticesB));

            // Tighten the triangle upper bound. Some configurations collapse to an exact answer.
            u_final = calculate_upper_bound_tight_mode(
                T_in, verticesB, neighborsB, global_lower_bound_sq,
                is_exact
            );

            // Decide whether the triangle remains in the work queue.
            if (is_exact)
            {
                // If exact value is found, it contributes to Global UB but doesn't need subdivision.
                survives = false;
            }
            else
            {
                // Standard pruning: UB^2 >= global_lower_bound_sq.
                survives = (u_final * u_final >= global_lower_bound_sq * EPS);
            }
        }


        // All valid u_final values (including exact ones) must contribute to the global maximum.
        float val = (idx < num_triangles_in) ? u_final : 0.0f;

        // Warp-level reduction
        val = warpReduceMax(val);
        if (laneId == 0) s_warp_max[warpId] = val;
        __syncthreads();

        // Block-level reduction (performed by the first warp)
        if (warpId == 0)
        {
            int num_warps = blockDim.x / WARP_SIZE; // Assuming blockDim is a multiple of 32
            val = (laneId < num_warps) ? s_warp_max[laneId] : 0.0f;
            val = warpReduceMax(val);

            // Atomic update to global memory (only one thread per block)
            if (laneId == 0 && val > 0.0f)
            {
                atomicMaxFloat(d_global_upper_bound, val);
            }
        }


        if (survives)
        {
            // Compact the survivor into the output queue.
            int output_idx = atomicAggInc(d_survivor_count, 1);

            // Store the upper bound for the next priority sort.
            d_out_uppers[output_idx] = u_final;

            // Copy the triangle geometry into the survivor queue.
            survivor_queue.p0x[output_idx] = T_in.p0.x;
            survivor_queue.p0y[output_idx] = T_in.p0.y;
            survivor_queue.p0z[output_idx] = T_in.p0.z;
            survivor_queue.p1x[output_idx] = T_in.p1.x;
            survivor_queue.p1y[output_idx] = T_in.p1.y;
            survivor_queue.p1z[output_idx] = T_in.p1.z;
            survivor_queue.p2x[output_idx] = T_in.p2.x;
            survivor_queue.p2y[output_idx] = T_in.p2.y;
            survivor_queue.p2z[output_idx] = T_in.p2.z;

            survivor_queue.tri_idx0[output_idx] = T_in.tri_idx0;
            survivor_queue.tri_idx1[output_idx] = T_in.tri_idx1;
            survivor_queue.tri_idx2[output_idx] = T_in.tri_idx2;
        }
    }

    //  Global Memory
    __device__ __forceinline__ float3 compute_Q_on_the_fly(
        float3 p,
        int tri_idx,
        MeshVerticesSoA verticesB)
    {
        float3 A, B, C;
        int base = tri_idx * 3;
        A.x = __ldg(&verticesB.x[base + 0]);
        A.y = __ldg(&verticesB.y[base + 0]);
        A.z = __ldg(&verticesB.z[base + 0]);
        B.x = __ldg(&verticesB.x[base + 1]);
        B.y = __ldg(&verticesB.y[base + 1]);
        B.z = __ldg(&verticesB.z[base + 1]);
        C.x = __ldg(&verticesB.x[base + 2]);
        C.y = __ldg(&verticesB.y[base + 2]);
        C.z = __ldg(&verticesB.z[base + 2]);
        return closestPointOnTriangle(p, A, B, C);
    }


    __device__ float calculate_t_split(
        float3 p0, float3 p1,
        int id0, int id1,
        MeshVerticesSoA verticesB
    )
    {
        float3 q0 = compute_Q_on_the_fly(p0, id0, verticesB);
        float3 q1 = compute_Q_on_the_fly(p1, id1, verticesB);

        float3 N = q1 - q0;
        float len_sq = dot(N, N);
        if (len_sq < 1e-12f) return 0.5f;

        float3 C = (q0 + q1) * 0.5f;
        float3 Dir = p1 - p0;
        float denom = dot(N, Dir);

        if (fabsf(denom) < 1e-12f) return 0.5f;

        float t = dot(N, C - p0) / denom;
        return fmaxf(0.1f, fminf(0.9f, t));
    }


    // 2.  Kernel (Hybrid 4x: t-split + midpoint)


    __global__ void kernel_subdivide_hybrid_4x(
        TriangleWorkQueueSoA input_queue,
        int start_offset,
        int num_items,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output_queue,
        int write_offset_start,
        float* d_global_lower_bound_sq)
    {
        __shared__ float s_warp_max[32];

        int tid = threadIdx.x;
        int idx = tid + blockIdx.x * blockDim.x;
        int laneId = tid & 0x1f;
        int warpId = tid >> 5;

        float thread_max_dist_sq = 0.0f;
        bool active = (idx < num_items);

        if (active)
        {
            int read_idx = start_offset + idx;


            float3 p0 = {input_queue.p0x[read_idx], input_queue.p0y[read_idx], input_queue.p0z[read_idx]};
            float3 p1 = {input_queue.p1x[read_idx], input_queue.p1y[read_idx], input_queue.p1z[read_idx]};
            float3 p2 = {input_queue.p2x[read_idx], input_queue.p2y[read_idx], input_queue.p2z[read_idx]};
            int i0 = input_queue.tri_idx0[read_idx];
            int i1 = input_queue.tri_idx1[read_idx];
            int i2 = input_queue.tri_idx2[read_idx];


            float l01 = dot(p1 - p0, p1 - p0);
            float l12 = dot(p2 - p1, p2 - p1);
            float l20 = dot(p0 - p2, p0 - p2);

            float3 v0, v1, v2;
            int iv0, iv1, iv2;

            if (l01 >= l12 && l01 >= l20)
            {
                v0 = p0;
                v1 = p1;
                v2 = p2;
                iv0 = i0;
                iv1 = i1;
                iv2 = i2;
            }
            else if (l12 >= l20)
            {
                v0 = p1;
                v1 = p2;
                v2 = p0;
                iv0 = i1;
                iv1 = i2;
                iv2 = i0;
            }
            else
            {
                v0 = p2;
                v1 = p0;
                v2 = p1;
                iv0 = i2;
                iv1 = i0;
                iv2 = i1;
            }


            float t = calculate_t_split(v0, v1, iv0, iv1, verticesB);


            //     float3 n0 = get_face_normal_soa_direct(verticesB, iv0);
            //     float3 n1 = get_face_normal_soa_direct(verticesB, iv1);

            //     if (fabsf(dot(n0, n1)) < 0.98f)

            //         t = calculate_t_split(v0, v1, iv0, iv1, verticesB);


            float3 m1 = v0 + (v1 - v0) * t;


            float3 eL_01 = m1 - v0;
            float lL_01 = dot(eL_01, eL_01);
            float3 eL_12 = v2 - m1;
            float lL_12 = dot(eL_12, eL_12);
            float3 eL_20 = v0 - v2;
            float lL_20 = dot(eL_20, eL_20);

            float3 m2_L;
            int longest_L;

            if (lL_01 >= lL_12 && lL_01 >= lL_20)
            {
                m2_L = (v0 + m1) * 0.5f;
                longest_L = 0;
            }
            else if (lL_12 >= lL_20)
            {
                m2_L = (m1 + v2) * 0.5f;
                longest_L = 1;
            }
            else
            {
                m2_L = (v2 + v0) * 0.5f;
                longest_L = 2;
            }


            float3 eR_01 = v1 - m1;
            float lR_01 = dot(eR_01, eR_01);
            float3 eR_12 = v2 - v1;
            float lR_12 = dot(eR_12, eR_12);
            float3 eR_20 = m1 - v2;
            float lR_20 = dot(eR_20, eR_20);

            float3 m2_R;
            int longest_R;

            if (lR_01 >= lR_12 && lR_01 >= lR_20)
            {
                m2_R = (m1 + v1) * 0.5f;
                longest_R = 0;
            }
            else if (lR_12 >= lR_20)
            {
                m2_R = (v1 + v2) * 0.5f;
                longest_R = 1;
            }
            else
            {
                m2_R = (v2 + m1) * 0.5f;
                longest_R = 2;
            }


            float d_m1_sq, d_m2L_sq, d_m2R_sq;
            int i_m1, i_m2L, i_m2R;

            coherentPointsToMeshDistanceSq(
                m1, m2_L, m2_R,
                bvhB, verticesB, deepB,
                d_m1_sq, i_m1,
                d_m2L_sq, i_m2L,
                d_m2R_sq, i_m2R
            );

            thread_max_dist_sq = fmaxf(d_m1_sq, fmaxf(d_m2L_sq, d_m2R_sq));


            int base = write_offset_start + idx * 4;

            auto write_tri = [&](int slot,
                                 float3 tp0, float3 tp1, float3 tp2,
                                 int ti0, int ti1, int ti2)
            {
                int k = base + slot;
                output_queue.p0x[k] = tp0.x;
                output_queue.p0y[k] = tp0.y;
                output_queue.p0z[k] = tp0.z;
                output_queue.p1x[k] = tp1.x;
                output_queue.p1y[k] = tp1.y;
                output_queue.p1z[k] = tp1.z;
                output_queue.p2x[k] = tp2.x;
                output_queue.p2y[k] = tp2.y;
                output_queue.p2z[k] = tp2.z;
                output_queue.tri_idx0[k] = ti0;
                output_queue.tri_idx1[k] = ti1;
                output_queue.tri_idx2[k] = ti2;
            };


            //  longest_L

            // longest_L == 0:  v0-m1


            // longest_L == 1:  m1-v2


            // longest_L == 2:  v2-v0


            if (longest_L == 0)
            {
                write_tri(0, v0, m2_L, v2, iv0, i_m2L, iv2);
                write_tri(1, m2_L, m1, v2, i_m2L, i_m1, iv2);
            }
            else if (longest_L == 1)
            {
                write_tri(0, v0, m1, m2_L, iv0, i_m1, i_m2L);
                write_tri(1, v0, m2_L, v2, iv0, i_m2L, iv2);
            }
            else // longest_L == 2
            {
                write_tri(0, v0, m1, m2_L, iv0, i_m1, i_m2L);
                write_tri(1, m2_L, m1, v2, i_m2L, i_m1, iv2);
            }


            //  longest_R

            // longest_R == 0:  m1-v1


            // longest_R == 1:  v1-v2


            // longest_R == 2:  v2-m1


            if (longest_R == 0)
            {
                write_tri(2, m1, m2_R, v2, i_m1, i_m2R, iv2);
                write_tri(3, m2_R, v1, v2, i_m2R, iv1, iv2);
            }
            else if (longest_R == 1)
            {
                write_tri(2, m1, v1, m2_R, i_m1, iv1, i_m2R);
                write_tri(3, m1, m2_R, v2, i_m1, i_m2R, iv2);
            }
            else // longest_R == 2
            {
                write_tri(2, m1, v1, m2_R, i_m1, iv1, i_m2R);
                write_tri(3, m2_R, v1, v2, i_m2R, iv1, iv2);
            }
        }


        float val = active ? thread_max_dist_sq : 0.0f;
        val = warpReduceMax(val);
        if (laneId == 0) s_warp_max[warpId] = val;
        __syncthreads();

        if (warpId == 0)
        {
            int num_warps = blockDim.x / WARP_SIZE;
            val = (laneId < num_warps) ? s_warp_max[laneId] : 0.0f;
            val = warpReduceMax(val);
            if (laneId == 0 && val > 0.0f) atomicMaxFloat(d_global_lower_bound_sq, val);
        }
    }


    // Device Helper: Copy Triangle (Passthrough)

    __device__ __forceinline__ void device_copy_triangle(
        TriangleWorkQueueSoA input,
        int read_idx,
        TriangleWorkQueueSoA output,
        int write_idx)
    {
        // Copy Geometry
        output.p0x[write_idx] = input.p0x[read_idx];
        output.p0y[write_idx] = input.p0y[read_idx];
        output.p0z[write_idx] = input.p0z[read_idx];
        output.p1x[write_idx] = input.p1x[read_idx];
        output.p1y[write_idx] = input.p1y[read_idx];
        output.p1z[write_idx] = input.p1z[read_idx];
        output.p2x[write_idx] = input.p2x[read_idx];
        output.p2y[write_idx] = input.p2y[read_idx];
        output.p2z[write_idx] = input.p2z[read_idx];

        // Copy Indices
        output.tri_idx0[write_idx] = input.tri_idx0[read_idx];
        output.tri_idx1[write_idx] = input.tri_idx1[read_idx];
        output.tri_idx2[write_idx] = input.tri_idx2[read_idx];
    }


    // Device Helper: Subdivide Midpoint

    __device__ __forceinline__ float device_subdivide_midpoint(
        TriangleWorkQueueSoA input,
        int read_idx,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output,
        int base_write_idx)
    {
        // 1. Load Data
        float3 p0 = {input.p0x[read_idx], input.p0y[read_idx], input.p0z[read_idx]};
        float3 p1 = {input.p1x[read_idx], input.p1y[read_idx], input.p1z[read_idx]};
        float3 p2 = {input.p2x[read_idx], input.p2y[read_idx], input.p2z[read_idx]};

        int i0 = input.tri_idx0[read_idx];
        int i1 = input.tri_idx1[read_idx];
        int i2 = input.tri_idx2[read_idx];

        // 2. Compute Midpoints
        float3 m0 = (p0 + p1) * 0.5f;
        float3 m1 = (p1 + p2) * 0.5f;
        float3 m2 = (p2 + p0) * 0.5f;

        // 3. Distance Query
        float d_m0_sq, d_m1_sq, d_m2_sq;
        int i_m0, i_m1, i_m2;

        coherentPointsToMeshDistanceSq(
            m0, m1, m2, bvhB, verticesB, deepB,
            d_m0_sq, i_m0, d_m1_sq, i_m1, d_m2_sq, i_m2
        );
        // pointToMeshDistanceSq(m0, bvhB, verticesB, deepB, d_m0_sq, i_m0);
        // pointToMeshDistanceSq(m1, bvhB, verticesB, deepB, d_m1_sq, i_m1);
        // pointToMeshDistanceSq(m2, bvhB, verticesB, deepB, d_m2_sq, i_m2);

        // 4. Write Output (4 children)
        auto write_tri = [&](int offset, float3 tp0, float3 tp1, float3 tp2,
                             int ti0, int ti1, int ti2)
        {
            int k = base_write_idx + offset;
            output.p0x[k] = tp0.x;
            output.p0y[k] = tp0.y;
            output.p0z[k] = tp0.z;
            output.p1x[k] = tp1.x;
            output.p1y[k] = tp1.y;
            output.p1z[k] = tp1.z;
            output.p2x[k] = tp2.x;
            output.p2y[k] = tp2.y;
            output.p2z[k] = tp2.z;
            output.tri_idx0[k] = ti0;
            output.tri_idx1[k] = ti1;
            output.tri_idx2[k] = ti2;
        };

        write_tri(0, p0, m0, m2, i0, i_m0, i_m2);
        write_tri(1, p1, m1, m0, i1, i_m1, i_m0);
        write_tri(2, p2, m2, m1, i2, i_m2, i_m1);
        write_tri(3, m0, m1, m2, i_m0, i_m1, i_m2);

        return fmaxf(d_m0_sq, fmaxf(d_m1_sq, d_m2_sq));
    }


    // Device Helper: Subdivide Longest Edge

    __device__ __forceinline__ float device_subdivide_longest(
        TriangleWorkQueueSoA input,
        int read_idx,
        const g_box* bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output,
        int base_write_idx)
    {
        // 1. Load Geometry
        float3 p0 = {input.p0x[read_idx], input.p0y[read_idx], input.p0z[read_idx]};
        float3 p1 = {input.p1x[read_idx], input.p1y[read_idx], input.p1z[read_idx]};
        float3 p2 = {input.p2x[read_idx], input.p2y[read_idx], input.p2z[read_idx]};

        // Find Longest Edge
        float3 e01 = p1 - p0;
        float l01 = dot(e01, e01);
        float3 e12 = p2 - p1;
        float l12 = dot(e12, e12);
        float3 e20 = p0 - p2;
        float l20 = dot(e20, e20);

        float3 v0, v1, v2;
        if (l01 >= l12 && l01 >= l20)
        {
            v0 = p0;
            v1 = p1;
            v2 = p2;
        }
        else if (l12 >= l01 && l12 >= l20)
        {
            v0 = p1;
            v1 = p2;
            v2 = p0;
        }
        else
        {
            v0 = p2;
            v1 = p0;
            v2 = p1;
        }

        // Compute Split Points
        float3 q0 = (v0 + v1) * 0.5f;

        float3 ea_01 = q0 - v0;
        float la_01 = dot(ea_01, ea_01);
        float3 ea_12 = v2 - q0;
        float la_12 = dot(ea_12, ea_12);
        float3 ea_20 = v0 - v2;
        float la_20 = dot(ea_20, ea_20);

        float3 q1;
        if (la_01 >= la_12 && la_01 >= la_20) q1 = (v0 + q0) * 0.5f;
        else if (la_12 >= la_01 && la_12 >= la_20) q1 = (q0 + v2) * 0.5f;
        else q1 = (v2 + v0) * 0.5f;

        float3 eb_01 = v1 - q0;
        float lb_01 = dot(eb_01, eb_01);
        float3 eb_12 = v2 - v1;
        float lb_12 = dot(eb_12, eb_12);
        float3 eb_20 = q0 - v2;
        float lb_20 = dot(eb_20, eb_20);

        float3 q2;
        if (lb_01 >= lb_12 && lb_01 >= lb_20) q2 = (q0 + v1) * 0.5f;
        else if (lb_12 >= lb_01 && lb_12 >= lb_20) q2 = (v1 + v2) * 0.5f;
        else q2 = (v2 + q0) * 0.5f;

        // Distance Query
        float d_q0_sq, d_q1_sq, d_q2_sq;
        int i_q0, i_q1, i_q2;

        coherentPointsToMeshDistanceSq(
            q0, q1, q2, bvhB, verticesB, deepB,
            d_q0_sq, i_q0, d_q1_sq, i_q1, d_q2_sq, i_q2
        );
        // pointToMeshDistanceSq(q0, bvhB, verticesB, deepB, d_q0_sq, i_q0);
        // pointToMeshDistanceSq(q1, bvhB, verticesB, deepB, d_q1_sq, i_q1);
        // pointToMeshDistanceSq(q2, bvhB, verticesB, deepB, d_q2_sq, i_q2);

        // Re-determine vertices and indices for writing
        int i0 = input.tri_idx0[read_idx];
        int i1 = input.tri_idx1[read_idx];
        int i2 = input.tri_idx2[read_idx];

        int iv0, iv1, iv2;
        if (l01 >= l12 && l01 >= l20)
        {
            iv0 = i0;
            iv1 = i1;
            iv2 = i2;
        }
        else if (l12 >= l01 && l12 >= l20)
        {
            iv0 = i1;
            iv1 = i2;
            iv2 = i0;
        }
        else
        {
            iv0 = i2;
            iv1 = i0;
            iv2 = i1;
        }

        float3 m1 = q0;
        int i_m1 = i_q0;
        float3 m2_a = q1;
        int i_m2a = i_q1;
        float3 m2_b = q2;
        int i_m2b = i_q2;

        // Write Output
        auto write_t = [&](int offset, float3 tp0, float3 tp1, float3 tp2,
                           int ti0, int ti1, int ti2)
        {
            int k = base_write_idx + offset;
            output.p0x[k] = tp0.x;
            output.p0y[k] = tp0.y;
            output.p0z[k] = tp0.z;
            output.p1x[k] = tp1.x;
            output.p1y[k] = tp1.y;
            output.p1z[k] = tp1.z;
            output.p2x[k] = tp2.x;
            output.p2y[k] = tp2.y;
            output.p2z[k] = tp2.z;
            output.tri_idx0[k] = ti0;
            output.tri_idx1[k] = ti1;
            output.tri_idx2[k] = ti2;
        };

        // Split A logic
        if (la_01 >= la_12 && la_01 >= la_20)
        {
            write_t(0, v0, m2_a, v2, iv0, i_m2a, iv2);
            write_t(1, m2_a, m1, v2, i_m2a, i_m1, iv2);
        }
        else if (la_12 >= la_01 && la_12 >= la_20)
        {
            write_t(0, v0, m1, m2_a, iv0, i_m1, i_m2a);
            write_t(1, v0, m2_a, v2, iv0, i_m2a, iv2);
        }
        else
        {
            write_t(0, m2_a, m1, v2, i_m2a, i_m1, iv2);
            write_t(1, v0, m1, m2_a, iv0, i_m1, i_m2a);
        }

        // Split B logic
        if (lb_01 >= lb_12 && lb_01 >= lb_20)
        {
            write_t(2, m1, m2_b, v2, i_m1, i_m2b, iv2);
            write_t(3, m2_b, v1, v2, i_m2b, iv1, iv2);
        }
        else if (lb_12 >= lb_01 && lb_12 >= lb_20)
        {
            write_t(2, m1, v1, m2_b, i_m1, iv1, i_m2b);
            write_t(3, m1, m2_b, v2, i_m1, i_m2b, iv2);
        }
        else
        {
            write_t(2, m2_b, v1, v2, i_m2b, iv1, iv2);
            write_t(3, m1, v1, m2_b, i_m1, iv1, i_m2b);
        }

        return fmaxf(d_q0_sq, fmaxf(d_q1_sq, d_q2_sq));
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
    )
    {
        // Shared Memory: 32 floats for reduction + 2 ints for params
        __shared__ float s_warp_max[32];
        __shared__ int s_params[2]; // [0] = num_priority, [1] = count_mid

        const int tid = threadIdx.x;
        const int laneId = tid & 0x1f;
        const int warpId = tid >> 5;
        const int idx = tid + blockIdx.x * blockDim.x;


        if (d_stop_flag && *d_stop_flag) return;


        // The free-space budget determines how many active items may be subdivided this round.
        if (tid == 0)
        {
            const int total_active = __ldg(&d_counters[0]);
            const int count_mid = __ldg(&d_counters[1]);

            const long long available = (long long)max_queue_size - num_items;

            int max_subdiv = (int)((float)available * 0.333333333f);
            max_subdiv = min(max_subdiv, num_items);

            const int num_priority = min(total_active, max_subdiv);

            s_params[0] = num_priority;
            s_params[1] = count_mid;

            // The cull kernel consumes the total number of generated output triangles.
            if (d_total_output_count)
            {
                *d_total_output_count = (num_priority << 2) + (num_items - num_priority);
            }
        }

        __syncthreads();


        if (idx >= num_items) return;


        const int num_priority = s_params[0];
        const int count_mid = s_params[1];

        const bool is_active = (idx < num_priority);


        // Deferred Start = num_priority * 4
        // Deferred Offset = idx - num_priority
        // Deferred Pos = num_priority * 3 + idx
        const int write_idx = is_active
                                  ? (idx << 2)
                                  : ((num_priority << 2) + idx - num_priority);


        float thread_max_dist_sq = 0.0f;

        if (write_idx < max_queue_size)
        {
            if (is_active)
            {
                // Midpoint items are packed first, then longest-edge items.
                if (idx < count_mid)
                {
                    thread_max_dist_sq = device_subdivide_midpoint(
                        input, idx, bvhB, verticesB, deepB, output, write_idx);
                }
                else
                {
                    thread_max_dist_sq = device_subdivide_longest(
                        input, idx, bvhB, verticesB, deepB, output, write_idx);
                }
            }
            else
            {
                device_copy_triangle(input, idx, output, write_idx);
            }
        }

        // Reduce the largest lower-bound contribution produced by this block.
        float val = is_active ? thread_max_dist_sq : 0.0f;

        // Step A: Warp Reduce
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
        }

        // Lane 0 holds the max for the warp
        if (laneId == 0) s_warp_max[warpId] = val;
        __syncthreads();

        // Step B: Block Reduce (Run only by Warp 0)
        if (warpId == 0)
        {
            const int num_warps = blockDim.x >> 5;
            val = (laneId < num_warps) ? s_warp_max[laneId] : 0.0f;

#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
            }

            // Update the global lower bound once per block.
            if (laneId == 0 && val > 0.0f)
            {
                atomicMaxFloat(d_global_lower_bound_sq, val);
            }
        }
    }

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
    )
    {
        __shared__ float s_warp_max[32];

        int tid = threadIdx.x;
        int idx = tid + blockIdx.x * blockDim.x;
        int laneId = tid & 0x1f;
        int warpId = tid >> 5;

        float thread_max_dist_sq = 0.0f;


        int total_active = __ldg(&d_counters[0]);
        int count_mid = __ldg(&d_counters[1]);

        // Respect the remaining queue capacity before scheduling midpoint subdivision.
        long long available = (long long)max_queue_size - num_survivors;
        int max_subdiv = (int)((float)available * 0.333333333f);
        max_subdiv = min(max_subdiv, num_survivors);
        int num_priority = min(total_active, max_subdiv);

        // Midpoint work is packed ahead of longest-edge work.
        int actual_mid_count = min(count_mid, num_priority);
        bool active = (idx < actual_mid_count);


        if (active)
        {
            int read_idx = idx;
            int write_idx = idx << 2;

            thread_max_dist_sq = device_subdivide_midpoint(
                input, read_idx,
                bvhB, verticesB, deepB,
                output, write_idx
            );
        }

        // Reduce the per-thread contributions to one block-wide maximum.
        float val = active ? thread_max_dist_sq : 0.0f;
        val = warpReduceMax(val);
        if (laneId == 0) s_warp_max[warpId] = val;
        __syncthreads();

        if (warpId == 0)
        {
            int num_warps = blockDim.x >> 5;
            val = (laneId < num_warps) ? s_warp_max[laneId] : 0.0f;
            val = warpReduceMax(val);
            if (laneId == 0 && val > 0.0f)
            {
                atomicMaxFloat(d_global_lower_bound_sq, val);
            }
        }
    }

    __global__ void kernel_subdivide_longest_blind(
        TriangleWorkQueueSoA input,
        const int* __restrict__ d_counters, // [0]: total_active, [1]: count_mid
        int num_survivors,
        int max_queue_size,
        const g_box* __restrict__ bvhB,
        MeshVerticesSoA verticesB,
        int deepB,
        TriangleWorkQueueSoA output,
        float* d_global_lower_bound_sq
    )
    {
        // Shared Memory for Reduction

        __shared__ float s_warp_max[32];

        int tid = threadIdx.x;
        int idx = tid + blockIdx.x * blockDim.x;
        int laneId = tid & 0x1f;
        int warpId = tid >> 5;

        float thread_max_dist_sq = 0.0f;


        int total_active = __ldg(&d_counters[0]);
        int count_mid = __ldg(&d_counters[1]);


        long long available = (long long)max_queue_size - num_survivors;
        int max_subdiv = (int)((float)available * 0.333333333f);
        max_subdiv = min(max_subdiv, num_survivors);

        int num_priority = min(total_active, max_subdiv);


        // Longest-edge work starts after the midpoint segment of the active queue.
        int count_long = max(num_priority - count_mid, 0);
        bool active = (idx < count_long);


        if (active)
        {
            int read_idx = count_mid + idx;

            // Midpoint children occupy the first contiguous region in the output queue.
            int write_idx = (count_mid << 2) + (idx << 2);

            thread_max_dist_sq = device_subdivide_longest(
                input, read_idx,
                bvhB, verticesB, deepB,
                output, write_idx
            );
        }


        // Reduce the largest lower-bound contribution and publish it once per block.
        float val = active ? thread_max_dist_sq : 0.0f;

        // Warp Reduce
        val = warpReduceMax(val);
        if (laneId == 0) s_warp_max[warpId] = val;
        __syncthreads();

        // Block Reduce (Only Warp 0)
        if (warpId == 0)
        {
            int num_warps = blockDim.x >> 5;
            val = (laneId < num_warps) ? s_warp_max[laneId] : 0.0f;
            val = warpReduceMax(val);

            if (laneId == 0 && val > 0.0f)
            {
                atomicMaxFloat(d_global_lower_bound_sq, val);
            }
        }
    }
} // namespace HausdorffQuery
