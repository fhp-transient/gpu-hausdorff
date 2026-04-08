cmake_minimum_required(VERSION 3.31)
project(GpuAcceleratedCertifiedHausdorffDistance CUDA CXX C)

set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_CUDA_STANDARD 17)

# Configure host compiler optimization flags.
if(MSVC)
    # /O2 enables full optimization and /arch:AVX2 targets modern x86 CPUs.
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /O2 /arch:AVX2")
    set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} /O2 /arch:AVX2")
    add_compile_options(
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
            $<$<COMPILE_LANGUAGE:C>:/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
else()
    # Match the native architecture when building with GCC or Clang.
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -march=native")
    set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3 -march=native")
endif()

# Apply CUDA-only optimizations in Release builds.
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 --use_fast_math")

file(GLOB GPU_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/MyCuda/*.cu
                     ${CMAKE_CURRENT_SOURCE_DIR}/MyCuda/*.cpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/render/src/*.cpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/render/src/*.c)

add_executable(gpu_certified_hausdorff main.cu
        ${GPU_SOURCE})

target_compile_features(gpu_certified_hausdorff PRIVATE cxx_std_17)

set_target_properties(gpu_certified_hausdorff PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RUNTIME_LIBRARY Shared)

#target_link_libraries(gpu_certified_hausdorff ${CUDA_LIBRARIES})
target_include_directories(gpu_certified_hausdorff PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/CudaBase
        ${CMAKE_CURRENT_SOURCE_DIR}/MyCuda
        ${CMAKE_CURRENT_SOURCE_DIR}/External
        ${CMAKE_CURRENT_SOURCE_DIR}/render/src/include)
