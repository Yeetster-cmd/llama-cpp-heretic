cmake_minimum_required(VERSION 3.24)
project(heretic_abliterate LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP)

add_library(heretic-abliterate STATIC
    src/ablit_math.cpp
    src/ablit_math_cuda.cu
    src/ablit_basalt_runtime.cu
    src/ablit_basalt_engine.cpp
)

target_include_directories(heretic-abliterate PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include
)

target_compile_features(heretic-abliterate PUBLIC cxx_std_20)
set_target_properties(heretic-abliterate PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF
)

target_compile_definitions(heretic-abliterate PUBLIC ABLIT_HAS_CUDA=1)
target_link_libraries(heretic-abliterate PUBLIC CUDA::cublas CUDA::cudart)

if(OpenMP_CXX_FOUND)
    target_link_libraries(heretic-abliterate PUBLIC OpenMP::OpenMP_CXX)
endif()
