#ifndef BVH_BUILDER_H
#define BVH_BUILDER_H

#include <vector>

#include "Model.h"
#include "Type.cuh"

struct float3;

namespace BvhBuilder
{
    // Build a binary BVH on the CPU and return the leaf permutation.
    void buildOnCpu(
        const Model& model,
        int& out_deep,
        std::vector<float3>& out_sorted_vertices,
        std::vector<g_box>& out_bvh_nodes,
        std::vector<int>& out_permutation
    );

    void buildAdjacencyMap(
        const std::vector<glm::u32vec3>& triangles,
        std::vector<int>& out_adjacency
    );
}

#endif // BVH_BUILDER_H
