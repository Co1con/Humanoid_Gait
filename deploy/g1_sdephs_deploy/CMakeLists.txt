cmake_minimum_required(VERSION 3.16)
project(g1_sdephs_deploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Wall -Wextra -Wpedantic)

add_library(g1_sdephs_core STATIC
    src/sd_ephs_planner.cpp src/controller_core.cpp src/deploy_logger.cpp)
target_include_directories(g1_sdephs_core PUBLIC include)
set_target_properties(g1_sdephs_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(g1_sdephs_sil SHARED src/sil_c_api.cpp)
target_link_libraries(g1_sdephs_sil PRIVATE g1_sdephs_core)
# Match the default path in scripts/deploy/eval_mujoco_sil.py.
set_target_properties(g1_sdephs_sil PROPERTIES PREFIX "")

add_executable(test_planner_parity tests/test_planner_parity.cpp)
target_link_libraries(test_planner_parity PRIVATE g1_sdephs_core)
if(WIN32 AND MINGW)
    foreach(target g1_sdephs_sil test_planner_parity)
        target_link_options(${target} PRIVATE -static-libgcc -static-libstdc++)
    endforeach()
endif()
enable_testing()
add_test(NAME planner_parity COMMAND test_planner_parity
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/sdephs_student.bin"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference_trace.csv")

option(BUILD_REAL_ROBOT "Build Unitree SDK2 + TensorRT real-robot executables" ON)
set(UNITREE_SDK2_DIR "/home/unitree/Documents/unitree_sdk2/install/lib/cmake/unitree_sdk2" CACHE PATH "unitree_sdk2 CMake dir")

if(BUILD_REAL_ROBOT)
    find_package(unitree_sdk2 REQUIRED PATHS "${UNITREE_SDK2_DIR}" NO_DEFAULT_PATH)
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h
        PATHS /usr/include/aarch64-linux-gnu /usr/include /usr/local/TensorRT/include)
    find_library(TENSORRT_LIBRARY nvinfer
        PATHS /usr/lib/aarch64-linux-gnu /usr/lib /usr/local/TensorRT/lib)
    find_path(CUDA_INCLUDE_DIR cuda_runtime_api.h
        PATHS /usr/local/cuda/include /usr/include)
    find_library(CUDART_LIBRARY cudart
        PATHS /usr/local/cuda/lib64 /usr/lib/aarch64-linux-gnu)
    if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
        message(FATAL_ERROR "TensorRT headers or nvinfer library not found")
    endif()
    if(NOT CUDA_INCLUDE_DIR OR NOT CUDART_LIBRARY)
        message(FATAL_ERROR "CUDA headers or cudart library not found")
    endif()

    foreach(target sdephs_comm_policy_test sdephs_robot_deploy)
        add_executable(${target} src/${target}.cpp)
        target_include_directories(${target} PRIVATE ${TENSORRT_INCLUDE_DIR} ${CUDA_INCLUDE_DIR})
        target_link_libraries(${target} PRIVATE g1_sdephs_core unitree_sdk2
            ${TENSORRT_LIBRARY} ${CUDART_LIBRARY} pthread)
    endforeach()
endif()
