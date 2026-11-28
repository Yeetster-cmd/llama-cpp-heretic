# Out-of-tree Heretic ARA Runtime Abliteration library for llama.cpp
cmake_minimum_required(VERSION 3.14)

set(ABLIT_SOURCES
    src/ablit_math.cpp
    src/ablit_residuals.cpp
    src/ablit_lora_builder.cpp
)

if (GGML_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND ABLIT_SOURCES src/ablit_math_cuda.cu)
endif()

add_library(heretic-abliterate STATIC ${ABLIT_SOURCES})

set_target_properties(heretic-abliterate PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(heretic-abliterate PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(heretic-abliterate PUBLIC
    llama
    llama-common
    ggml
)

if (GGML_CUDA)
    set_target_properties(heretic-abliterate PROPERTIES CUDA_ARCHITECTURES "native")
    target_compile_definitions(heretic-abliterate PRIVATE ABLIT_USE_CUDA=1)
    target_link_libraries(heretic-abliterate PRIVATE CUDA::cublas CUDA::cudart)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
    target_link_libraries(heretic-abliterate PRIVATE OpenMP::OpenMP_CXX)
endif()

# Standalone math unit test
add_executable(test-abliteration tests/test_abliteration.cpp)
target_link_libraries(test-abliteration PRIVATE heretic-abliterate)
