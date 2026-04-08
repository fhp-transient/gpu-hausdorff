#ifndef OBJ_DRAW_MODEL_H
#define OBJ_DRAW_MODEL_H

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include <glm/glm.hpp>

#include "ModelMatrix.h"

class Model
{
public:
    uint32_t m_sizeof_T{4};
    uint32_t m_num_vtx{0};
    uint32_t m_num_tri{0};
    std::shared_ptr<std::vector<glm::vec3>> m_vtx{nullptr};
    std::shared_ptr<std::vector<glm::u32vec3>> m_tri{nullptr};
    std::shared_ptr<std::vector<glm::vec3>> m_nrm{nullptr};
    ModelMatrix mMat{};

public:
    Model();

    /**
     * @brief Initialize the model from an OBJ file.
     * @param model_path Path to the OBJ file.
     * @param scale Uniform scale factor.
     * @param shift Translation applied during import.
     * @param swap_xyz Whether to remap coordinates from (x, y, z) to (z, x, y).
     * @param shared_center Optional shared center used to align multiple models.
     * @param use_provided_center Whether to reuse the shared center instead of recomputing it.
     * @param auto_center Whether to center the mesh around its bounding-box midpoint.
     * @param remove_unused_vertices Whether to compact away unreferenced vertices.
     */
    bool initModel(const std::filesystem::path& model_path,
                   double scale,
                   glm::vec3 shift,
                   bool swap_xyz,
                   glm::dvec3* shared_center,
                   bool use_provided_center,
                   bool auto_center,
                   bool remove_unused_vertices);

    void memFree();
};

#endif // OBJ_DRAW_MODEL_H
