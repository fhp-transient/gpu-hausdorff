#include "BvhBuilder.cuh"

#include <algorithm>
#include <iostream>
#include <map>
#include <vector>

namespace
{
    void reorder(int x, int l, int mid, int r, const std::vector<int>& vis, std::vector<int>& buffer,
                 std::vector<int>& id)
    {
        for (int i = l; i <= r; i++)
        {
            buffer[i] = id[i];
        }
        int p1 = l;
        int p2 = mid + 1;
        for (int i = l; i <= r; i++)
        {
            if (vis[buffer[i]] == x)
            {
                id[p1] = buffer[i];
                p1++;
            }
            else
            {
                id[p2] = buffer[i];
                p2++;
            }
        }
    }

    void build(int x, int deep, const int MaxDeep, int l, int r,
               std::vector<int>& vis, std::vector<int>& buffer,
               const std::vector<float>& xc, const std::vector<float>& yc,
               const std::vector<float>& zc,
               std::vector<int>& xid, std::vector<int>& yid, std::vector<int>& zid)
    {
        // Stop when the recursion reaches a leaf range.
        if (deep == MaxDeep || l >= r)
        {
            return;
        }

        // Guard against accidental out-of-range access.
        if (l < 0 || r >= static_cast<int>(xid.size()))
        {
            return;
        }

        float dx = xc[xid[r]] - xc[xid[l]];
        float dy = yc[yid[r]] - yc[yid[l]];
        float dz = zc[zid[r]] - zc[zid[l]];

        std::vector<int>* id;
        std::vector<int>* other1;
        std::vector<int>* other2;
        if (dx >= dy && dx >= dz)
        {
            id = &xid;
            other1 = &yid;
            other2 = &zid;
        }
        else if (dy >= dz)
        {
            id = &yid;
            other1 = &xid;
            other2 = &zid;
        }
        else
        {
            id = &zid;
            other1 = &xid;
            other2 = &yid;
        }

        int mid = l + (r - l) / 2;
        for (int i = l; i <= mid; i++)
        {
            vis[(*id)[i]] = x;
        }

        reorder(x, l, mid, r, vis, buffer, *other1);
        reorder(x, l, mid, r, vis, buffer, *other2);
        reorder(x, l, mid, r, vis, buffer, *id);

        // Recurse into the left half first.
        build(x * 2, deep + 1, MaxDeep, l, mid, vis, buffer, xc, yc, zc, xid, yid, zid);

        if (mid + 1 <= r)
        {
            build(x * 2 + 1, deep + 1, MaxDeep, mid + 1, r, vis, buffer, xc, yc, zc, xid, yid, zid);
        }
    }
}

// Use an undirected edge key when building triangle adjacency.
struct EdgeKey
{
    int v1;
    int v2;

    bool operator<(const EdgeKey& other) const
    {
        if (v1 != other.v1) return v1 < other.v1;
        return v2 < other.v2;
    }

    EdgeKey(int a, int b)
    {
        v1 = std::min(a, b);
        v2 = std::max(a, b);
    }
};

void BvhBuilder::buildAdjacencyMap(
    const std::vector<glm::u32vec3>& triangles,
    std::vector<int>& out_adjacency)
{
    out_adjacency.assign(triangles.size() * 3, -1);

    // Map each edge to the first triangle that touched it.
    struct TriEdgeRef
    {
        int tri_idx;
        int edge_idx;
    };
    std::map<EdgeKey, TriEdgeRef> edge_history;

    for (int i = 0; i < static_cast<int>(triangles.size()); ++i)
    {
        glm::u32vec3 t = triangles[i];

        EdgeKey edges[3] = {
            EdgeKey(t.x, t.y),
            EdgeKey(t.y, t.z),
            EdgeKey(t.z, t.x)
        };

        for (int k = 0; k < 3; ++k)
        {
            if (edge_history.count(edges[k]))
            {
                TriEdgeRef neighbor = edge_history[edges[k]];
                out_adjacency[i * 3 + k] = neighbor.tri_idx;
                out_adjacency[neighbor.tri_idx * 3 + neighbor.edge_idx] = i;
            }
            else
            {
                edge_history[edges[k]] = {i, k};
            }
        }
    }
}

void BvhBuilder::buildOnCpu(
    const Model& model,
    int& out_deep,
    std::vector<float3>& out_sorted_vertices,
    std::vector<g_box>& out_bvh_nodes,
    std::vector<int>& out_permutation
)
{
    int numTri = model.m_num_tri;
    if (numTri == 0)
    {
        out_deep = 0;
        return;
    }

    // Compute the full binary-tree depth required for the leaf count.
    int temp = numTri;
    int deep = 0;
    while (temp > 0)
    {
        deep++;
        temp /= 2;
    }
    if (numTri > (1 << (deep - 1)))
    {
        deep++;
    }
    out_deep = deep;

    // Build centroid arrays for recursive reordering.
    std::vector<int> xid(numTri), yid(numTri), zid(numTri);
    std::vector<float> xc(numTri), yc(numTri), zc(numTri);
    for (int i = 0; i < numTri; i++) xid[i] = yid[i] = zid[i] = i;

    for (int i = 0; i < numTri; i++)
    {
        glm::u32vec3 indices = (*model.m_tri)[i];
        if (indices.x >= model.m_num_vtx || indices.y >= model.m_num_vtx || indices.z >= model.m_num_vtx)
        {
            std::cerr << "[BVH] Error: Triangle " << i << " has invalid vertex index! Skipping." << std::endl;
            xc[i] = FLT_MAX;
            yc[i] = FLT_MAX;
            zc[i] = FLT_MAX;
            continue;
        }

        float3 p1 = make_float3((*model.m_vtx)[indices.x].x, (*model.m_vtx)[indices.x].y, (*model.m_vtx)[indices.x].z);
        float3 p2 = make_float3((*model.m_vtx)[indices.y].x, (*model.m_vtx)[indices.y].y, (*model.m_vtx)[indices.y].z);
        float3 p3 = make_float3((*model.m_vtx)[indices.z].x, (*model.m_vtx)[indices.z].y, (*model.m_vtx)[indices.z].z);

        g_box box;
        box.set(p1);
        box.add(p2);
        box.add(p3);
        float3 center = box.center();

        xc[i] = center.x;
        yc[i] = center.y;
        zc[i] = center.z;
    }

    std::sort(xid.begin(), xid.end(), [&](int a, int b) { return xc[a] < xc[b]; });
    std::sort(yid.begin(), yid.end(), [&](int a, int b) { return yc[a] < yc[b]; });
    std::sort(zid.begin(), zid.end(), [&](int a, int b) { return zc[a] < zc[b]; });

    std::vector<int> vis(numTri * 2, 0);
    std::vector<int> buffer(numTri * 2, 0);
    build(1, 1, deep, 0, numTri - 1, vis, buffer, xc, yc, zc, xid, yid, zid);

    out_permutation = xid;

    // Materialize triangles in BVH leaf order.
    out_sorted_vertices.resize(numTri * 3);
    for (int i = 0; i < numTri; i++)
    {
        int original_tri_idx = xid[i];
        glm::u32vec3 indices = (*model.m_tri)[original_tri_idx];

        if (indices.x >= model.m_num_vtx || indices.y >= model.m_num_vtx || indices.z >= model.m_num_vtx)
        {
            float3 bad_v = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
            out_sorted_vertices[i * 3 + 0] = bad_v;
            out_sorted_vertices[i * 3 + 1] = bad_v;
            out_sorted_vertices[i * 3 + 2] = bad_v;
            continue;
        }

        glm::vec3 v0_glm = (*model.m_vtx)[indices.x];
        glm::vec3 v1_glm = (*model.m_vtx)[indices.y];
        glm::vec3 v2_glm = (*model.m_vtx)[indices.z];

        out_sorted_vertices[i * 3 + 0] = make_float3(v0_glm.x, v0_glm.y, v0_glm.z);
        out_sorted_vertices[i * 3 + 1] = make_float3(v1_glm.x, v1_glm.y, v1_glm.z);
        out_sorted_vertices[i * 3 + 2] = make_float3(v2_glm.x, v2_glm.y, v2_glm.z);
    }

    size_t num_leaf_nodes = 1 << (deep - 1);
    size_t total_nodes = 1 << deep;
    out_bvh_nodes.assign(total_nodes, g_box());

    // Initialize leaf bounding boxes.
    for (size_t i = 0; i < num_leaf_nodes; ++i)
    {
        size_t node_idx = i + num_leaf_nodes;
        if (i < static_cast<size_t>(numTri))
        {
            float3 p1 = out_sorted_vertices[i * 3 + 0];
            float3 p2 = out_sorted_vertices[i * 3 + 1];
            float3 p3 = out_sorted_vertices[i * 3 + 2];
            out_bvh_nodes[node_idx].set(p1);
            out_bvh_nodes[node_idx].add(p2);
            out_bvh_nodes[node_idx].add(p3);
            out_bvh_nodes[node_idx].setLeftChildIdx(static_cast<int>(i));
        }
        else
        {
            out_bvh_nodes[node_idx]._min = make_float4(FLT_MAX, FLT_MAX, FLT_MAX, 0.0f);
            out_bvh_nodes[node_idx]._max = make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, 0.0f);
        }
    }

    // Merge internal nodes bottom-up.
    for (size_t i = num_leaf_nodes - 1; i > 0; --i)
    {
        out_bvh_nodes[i] = out_bvh_nodes[i * 2];
        out_bvh_nodes[i].add(out_bvh_nodes[i * 2 + 1]);
        out_bvh_nodes[i].setLeftChildIdx(static_cast<int>(i * 2));
        out_bvh_nodes[i]._max.w = 0.0f;
    }
}
