#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>

#include "ComputationManager.cuh"
#include "helper_cuda.h"

void print_performance_data(
    const std::string& model_name,
    const ComputationManager& manager,
    const double init_ms,
    const double run_ms
)
{
    // Print machine-readable performance data at the end of the run.
    std::cout << "---PERFORMANCE_DATA_START---" << std::endl;
    std::cout << "{" << std::endl;
    std::cout << R"(  "ModelName": ")" << model_name << "\"," << std::endl;
    std::cout << "  \"VertexCount\": " << manager.m_modelA.m_num_vtx << "," << std::endl;
    std::cout << "  \"FaceCount\": " << manager.m_modelA.m_num_tri << "," << std::endl;
    std::cout << "  \"TotalRuntime_ms\": " << run_ms + init_ms << "," << std::endl;
    std::cout << "  \"Iterations\": " << manager.m_total_iterations << "," << std::endl;
    std::cout << "  \"Final_Upper_HD\": " << manager.m_final_hd_upper << "," << std::endl;
    std::cout << "  \"Final_Lower_HD\": " << manager.m_final_hd_lower << "," << std::endl;
    std::cout << "  \"NormDiff\": " << manager.m_normal_diff << "," << std::endl;
    std::cout << "  \"InitTime_ms\": " << init_ms << "," << std::endl;
    std::cout << "  \"Init_LoadModels_ms\": " << manager.m_init_profile.load_models_ms << "," << std::endl;
    std::cout << "  \"Init_SceneParams_ms\": " << manager.m_init_profile.scene_params_ms << "," << std::endl;
    std::cout << "  \"Init_BuildBVH_CPU_ms\": " << manager.m_init_profile.build_bvh_cpu_ms << "," << std::endl;
    std::cout << "  \"Init_AllocFixedGPU_ms\": " << manager.m_init_profile.alloc_fixed_gpu_ms << "," << std::endl;
    std::cout << "  \"Init_CalcMaxQueue_ms\": " << manager.m_init_profile.calc_max_queue_ms << "," << std::endl;
    std::cout << "  \"Init_AllocDynamicGPU_ms\": " << manager.m_init_profile.alloc_dynamic_gpu_ms << "," << std::endl;
    std::cout << "  \"Init_TransferToGPU_ms\": " << manager.m_init_profile.transfer_to_gpu_ms << "," << std::endl;
    std::cout << "  \"MainLoopTime_ms\": " << run_ms << "," << std::endl;
    std::cout << "  \"InitialQueueSize\": " << manager.m_modelA.m_num_tri << "," << std::endl;
    std::cout << "  \"outOfMemory\": " << static_cast<int>(manager.outOfMemory) << "," << std::endl;
    std::cout << "  \"DiagonalA\": " << manager.m_dA << std::endl;
    std::cout << "}" << std::endl;
    std::cout << "---PERFORMANCE_DATA_END---" << std::endl;
}

int main(int argc, char* argv[])
{
    if (argc != 5)
    {
        std::cerr << "Usage: " << argv[0]
            << " <path_to_model_A.obj> <path_to_model_B.obj> <percentage of max_queue_size> <tolerance>"
            << std::endl;
        return -1;
    }

    std::cout << std::fixed;
    std::cout << std::setprecision(14);

    std::string modelA_path = argv[1];
    std::string modelB_path = argv[2];
    std::string model_name = std::filesystem::path(modelA_path).stem().string();

    std::cout << "Model A Path: " << modelA_path << std::endl;
    std::cout << "Model B Path: " << modelB_path << std::endl;

    using Clock = std::chrono::high_resolution_clock;

    ComputationManager manager;
    manager.percentage_of_max_queue_size = std::stof(argv[3]);
    manager.m_tolerance = std::stof(argv[4]);

    checkCudaErrors(cudaSetDevice(0));
    checkCudaErrors(cudaFree(nullptr));
    checkCudaErrors(cudaDeviceSynchronize());

    auto init_start_time = Clock::now();
    bool success = manager.init(modelA_path, modelB_path);

    // Make sure all GPU initialization work has completed.
    checkCudaErrors(cudaDeviceSynchronize());

    auto init_end_time = Clock::now();

    if (success)
    {
        auto run_start_time = Clock::now();

        manager.run();

        checkCudaErrors(cudaDeviceSynchronize());
        auto run_end_time = Clock::now();

        auto init_duration = std::chrono::duration_cast<std::chrono::microseconds>(init_end_time - init_start_time)
            .count() / 1000.0;
        auto run_duration = std::chrono::duration_cast<std::chrono::microseconds>(run_end_time - run_start_time)
            .count() / 1000.0;
        print_performance_data(model_name, manager, init_duration, run_duration);
    }
    else
    {
        std::cerr << "Initialization failed." << std::endl;
    }

    return 0;
}
