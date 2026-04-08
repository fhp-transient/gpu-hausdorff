#pragma once

#include "CudaBase/helper_math.h"
#include <cstring>
#include <float.h>

#ifndef USE_14Dop
#endif // !USE_14Dop

#ifdef USE_14Dop
struct g_box
{
    float3 _min, _max;
    float4 minCorner;
    float4 maxCorner;
    __host__ __device__

    inline void add(const g_box& b)
    {
        _min = fminf(_min, b._min);
        _max = fmaxf(_max, b._max);
        minCorner = fminf(minCorner, b.minCorner);
        maxCorner = fmaxf(maxCorner, b.maxCorner);
    }

    __host__ __device__

    inline void add(const float3& v)
    {
        _min = fminf(_min, v);
        _max = fmaxf(_max, v);
        float4 temp = make_float4(v.x + v.y + v.z, v.x + v.y - v.z, v.x - v.y + v.z, v.x - v.y - v.z);
        minCorner = fminf(minCorner, temp);
        maxCorner = fmaxf(maxCorner, temp);
    }

    __host__ __device__

    inline void set(const float3& v)
    {
        _min = v;
        _max = v;
        minCorner = maxCorner = make_float4(v.x + v.y + v.z, v.x + v.y - v.z, v.x - v.y + v.z, v.x - v.y - v.z);
    }

    __host__ __device__

    inline float3 center()
    {
        return (_min + _max) * 0.5;
    }
};
#else
struct g_box
{
    float4 _min, _max;

    __host__ __device__ g_box()
    {
        _min = make_float4(FLT_MAX, FLT_MAX, FLT_MAX, 0.0f);
        _max = make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, 0.0f);
    }

    __host__ __device__ inline void add(const g_box& b)
    {
        _min.x = fminf(_min.x, b._min.x);
        _min.y = fminf(_min.y, b._min.y);
        _min.z = fminf(_min.z, b._min.z);

        _max.x = fmaxf(_max.x, b._max.x);
        _max.y = fmaxf(_max.y, b._max.y);
        _max.z = fmaxf(_max.z, b._max.z);
    }

    __host__ __device__ inline void add(const float3& v)
    {
        _min.x = fminf(_min.x, v.x);
        _min.y = fminf(_min.y, v.y);
        _min.z = fminf(_min.z, v.z);

        _max.x = fmaxf(_max.x, v.x);
        _max.y = fmaxf(_max.y, v.y);
        _max.z = fmaxf(_max.z, v.z);
    }

    __host__ __device__ inline void set(const float3& v)
    {
        float w_min = _min.w;
        float w_max = _max.w;

        _min = make_float4(v.x, v.y, v.z, w_min);
        _max = make_float4(v.x, v.y, v.z, w_max);
    }

    __host__ __device__ inline float3 center() const
    {
        return make_float3(
            (_min.x + _max.x) * 0.5f,
            (_min.y + _max.y) * 0.5f,
            (_min.z + _max.z) * 0.5f
        );
    }

    __host__ __device__ inline void setLeftChildIdx(int idx)
    {
#ifdef __CUDA_ARCH__
        _min.w = __int_as_float(idx);
#else
        std::memcpy(&_min.w, &idx, sizeof(int));
#endif
    }

    __host__ __device__ inline void setRightChildIdx(int idx)
    {
#ifdef __CUDA_ARCH__
        _max.w = __int_as_float(idx);
#else
        std::memcpy(&_max.w, &idx, sizeof(int));
#endif
    }

    __host__ __device__ inline int getLeftChildIdx() const
    {
#ifdef __CUDA_ARCH__
        return __float_as_int(_min.w);
#else
        int idx = 0;
        std::memcpy(&idx, &_min.w, sizeof(int));
        return idx;
#endif
    }

    __host__ __device__ inline int getRightChildIdx() const
    {
#ifdef __CUDA_ARCH__
        return __float_as_int(_max.w);
#else
        int idx = 0;
        std::memcpy(&idx, &_max.w, sizeof(int));
        return idx;
#endif
    }
};
#endif

struct g_bvtt_SoA
{
    int* a;
    int* b;
    float* min;
};

#include <vector>

struct DistanceResult
{
    float min;
    int lab;
    float sum_time;
    int oldId1, oldId2;
    int id1, id2;
    std::vector<float> times;
    std::vector<int> proDeeps;
    std::vector<int> bvtts;
};

struct HausdorffResult
{
    float lower_bound = 0.0f;
    float upper_bound = -1.0f;
    float total_time_ms = 0.0f;
    int final_queue_size = 0;
    long long total_triangles_processed = 0;
    bool terminated_early = false;

    std::vector<float> stage_times_ms;
};

struct HausdorffTriangle
{
    float3 p0, p1, p2;
    float dist0, dist1, dist2;
    int tri_idx0, tri_idx1, tri_idx2;
};

struct TriangleWorkQueueSoA
{
    float *p0x, *p0y, *p0z;
    float *p1x, *p1y, *p1z;
    float *p2x, *p2y, *p2z;
    int *tri_idx0, *tri_idx1, *tri_idx2;
};

struct MeshVerticesSoA
{
    const float* __restrict__ x;
    const float* __restrict__ y;
    const float* __restrict__ z;
};

enum SubdivMode : uint8_t
{
    SUBDIV_NONE = 0,
    SUBDIV_MIDPOINT = 1,
    SUBDIV_LONGEST4X = 2
};
