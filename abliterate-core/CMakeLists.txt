cmake_minimum_required(VERSION 3.14)

# Out-of-tree Heretic Runtime Abliteration library
# Attached to llama.cpp via -DHERETIC_ABLITERATE_DIR=...

add_library(heretic-abliterate STATIC
    src/ablit_math.cpp
    src/ablit_residuals.cpp
    src/ablit_lora_builder.cpp
)

set_target_properties(heretic-abliterate PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(heretic-abliterate PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(heretic-abliterate PUBLIC
    llama
    llama-common
)

target_compile_features(heretic-abliterate PUBLIC cxx_std_17)

# Enable OpenMP if available for fast multi-threaded row-norm & randomized SVD in System RAM
find_package(OpenMP)
if (OpenMP_CXX_FOUND)
    target_link_libraries(heretic-abliterate PUBLIC OpenMP::OpenMP_CXX)
endif()

# Unit test target
add_executable(test-abliteration
    tests/test_abliteration.cpp
)
target_link_libraries(test-abliteration PRIVATE heretic-abliterate)
target_compile_features(test-abliteration PRIVATE cxx_std_17)
