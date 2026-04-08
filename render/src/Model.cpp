#include "Model.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <glm/glm.hpp>

Model::Model() : m_vtx{std::make_shared<std::vector<glm::vec3>>()},
                 m_tri{std::make_shared<std::vector<glm::u32vec3>>()},
                 m_nrm{std::make_shared<std::vector<glm::vec3>>()}
{
}

bool Model::initModel(const std::filesystem::path& model_path,
                      double scale,
                      glm::vec3 shift,
                      bool swap_xyz,
                      glm::dvec3* shared_center,
                      bool use_provided_center,
                      bool auto_center,
                      bool remove_unused_vertices)
{
    std::vector<glm::u32vec3> triset;
    std::vector<glm::dvec3> vtxset;

    std::ifstream file(model_path);
    if (!file)
    {
        std::cerr << "[Model] Error: Cannot open file " << model_path << std::endl;
        return false;
    }

    std::string line;
    while (std::getline(file, line))
    {
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string token;
        iss >> token;

        if (token == "v")
        {
            double x, y, z;
            iss >> x >> y >> z;

            glm::dvec3 pos = glm::dvec3(x, y, z) * glm::dvec3(scale) + glm::dvec3(shift);
            if (swap_xyz)
            {
                pos = glm::dvec3(z, x, y) * glm::dvec3(scale) + glm::dvec3(shift);
            }

            vtxset.push_back(pos);
        }
        else if (token == "vt")
        {
            continue;
        }
        else if (token == "f")
        {
            std::vector<uint32_t> v_ids;
            std::string part;

            while (iss >> part)
            {
                size_t slash = part.find('/');
                uint32_t vid = (slash == std::string::npos)
                    ? std::stoul(part) - 1
                    : std::stoul(part.substr(0, slash)) - 1;
                v_ids.push_back(vid);
            }

            if (v_ids.size() >= 3)
            {
                triset.push_back(glm::u32vec3(v_ids[0], v_ids[1], v_ids[2]));
                if (v_ids.size() == 4)
                {
                    triset.push_back(glm::u32vec3(v_ids[0], v_ids[2], v_ids[3]));
                }
            }
        }
        else if (token == "p")
        {
            uint32_t vid;
            while (iss >> vid)
            {
                // Keep point-only OBJ files from being treated as empty.
                triset.push_back(glm::u32vec3(vid - 1, vid - 1, vid - 1));
            }
        }
    }

    if (triset.empty() || vtxset.empty()) return false;

    std::vector<glm::dvec3> final_vtxset;

    if (remove_unused_vertices)
    {
        std::vector<int> old_to_new_index(vtxset.size(), -1);

        for (const auto& tri : triset)
        {
            if (tri.x < old_to_new_index.size() && old_to_new_index[tri.x] == -1) old_to_new_index[tri.x] = -2;
            if (tri.y < old_to_new_index.size() && old_to_new_index[tri.y] == -1) old_to_new_index[tri.y] = -2;
            if (tri.z < old_to_new_index.size() && old_to_new_index[tri.z] == -1) old_to_new_index[tri.z] = -2;
        }

        final_vtxset.reserve(vtxset.size());
        int valid_vertex_count = 0;

        for (size_t i = 0; i < vtxset.size(); ++i)
        {
            if (old_to_new_index[i] == -2)
            {
                final_vtxset.push_back(vtxset[i]);
                old_to_new_index[i] = valid_vertex_count++;
            }
        }

        if (valid_vertex_count < static_cast<int>(vtxset.size()))
        {
            std::cout << "[Model] Warning: Removed " << (vtxset.size() - valid_vertex_count)
                << " unreferenced vertices." << std::endl;
        }

        for (auto& tri : triset)
        {
            if (tri.x >= old_to_new_index.size() || tri.y >= old_to_new_index.size() || tri.z >= old_to_new_index.size())
            {
                continue;
            }

            int nx = old_to_new_index[tri.x];
            int ny = old_to_new_index[tri.y];
            int nz = old_to_new_index[tri.z];
            if (nx == -1 || ny == -1 || nz == -1)
            {
                continue;
            }

            tri.x = nx;
            tri.y = ny;
            tri.z = nz;
        }
    }
    else
    {
        final_vtxset = std::move(vtxset);
        std::cout << "[Model] Info: Vertex cleaning skipped. Keeping all "
            << final_vtxset.size() << " vertices." << std::endl;
    }

    *m_tri = std::move(triset);
    m_num_tri = static_cast<uint32_t>(m_tri->size());

    // Center the model only when explicitly requested.
    if (!final_vtxset.empty() && auto_center)
    {
        glm::dvec3 center(0.0);

        if (use_provided_center && shared_center != nullptr)
        {
            center = *shared_center;
            std::cout << "[Model] Applying shared center shift." << std::endl;
        }
        else
        {
            glm::dvec3 min_bounds = glm::dvec3(std::numeric_limits<double>::max());
            glm::dvec3 max_bounds = glm::dvec3(-std::numeric_limits<double>::max());

            for (const auto& v : final_vtxset)
            {
                min_bounds = glm::min(min_bounds, v);
                max_bounds = glm::max(max_bounds, v);
            }
            center = (min_bounds + max_bounds) * 0.5;

            if (shared_center != nullptr) *shared_center = center;
            std::cout << "[Model] Calculated new center." << std::endl;
        }

        if (glm::dot(center, center) > 1e-4)
        {
            std::cout << "        Shift vector: (" << -center.x << ", " << -center.y << ", " << -center.z << ")"
                << std::endl;

            for (auto& v : final_vtxset)
            {
                v -= center;
            }
        }
    }

    m_vtx->resize(final_vtxset.size());
    for (size_t i = 0; i < final_vtxset.size(); ++i)
    {
        (*m_vtx)[i] = glm::vec3(final_vtxset[i]);
    }
    m_num_vtx = static_cast<uint32_t>(m_vtx->size());

    m_nrm->resize(m_num_vtx, glm::vec3(0.0f));

    for (uint32_t i = 0; i < m_num_tri; i++)
    {
        uint32_t vid1 = (*m_tri)[i].x;
        uint32_t vid2 = (*m_tri)[i].y;
        uint32_t vid3 = (*m_tri)[i].z;

        if (vid1 >= m_num_vtx || vid2 >= m_num_vtx || vid3 >= m_num_vtx) continue;

        glm::vec3 v1 = (*m_vtx)[vid1];
        glm::vec3 v2 = (*m_vtx)[vid2];
        glm::vec3 v3 = (*m_vtx)[vid3];

        glm::vec3 face_normal = glm::cross(v2 - v1, v3 - v1);

        (*m_nrm)[vid1] += face_normal;
        (*m_nrm)[vid2] += face_normal;
        (*m_nrm)[vid3] += face_normal;
    }

    for (uint32_t i = 0; i < m_num_vtx; i++)
    {
        glm::vec3& n = (*m_nrm)[i];
        float length = glm::length(n);
        if (length > 1e-8f)
        {
            n = glm::normalize(n);
        }
    }

#ifdef OUTPUT_MODEL_INFO
    for (uint32_t i = 0; i < m_num_vtx; i++)
    {
        glm::vec3 v = (*m_vtx)[i];
        glm::vec3 n = (*m_nrm)[i];
        std::cout << "[Model] Vertex " << i << ": Position(" << v.x << ", " << v.y << ", " << v.z
            << "), Normal(" << n.x << ", " << n.y << ", " << n.z << ")" << std::endl;
    }
#endif

    return true;
}

void Model::memFree()
{
    m_vtx.reset();
    m_tri.reset();
    m_nrm.reset();
}
