# Keep the minimum below 3.27: libtorch 2.0.1 still relies on the legacy FindCUDA module.
cmake_minimum_required(VERSION 3.18)

# rpg_vikit and catkin's bundled gtest still declare CMake 2.8, which CMake >= 4 rejects otherwise.
if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

project(gs_livo LANGUAGES CXX CUDA)

# ---------------------------------------------------------------------------
# Compiler flags (same effective flags as the original development build:
# -O3 with debug symbols, assert() left enabled)
# ---------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -pthread -fexceptions")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fexceptions")

find_package(OpenMP QUIET)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")

# ---------------------------------------------------------------------------
# libtorch (not vendored: run scripts/download_libtorch.sh)
# ---------------------------------------------------------------------------
set(LIBTORCH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libtorch" CACHE PATH "Root of the extracted libtorch")
if(NOT EXISTS "${LIBTORCH_DIR}/share/cmake/Torch/TorchConfig.cmake")
  message(FATAL_ERROR
    "libtorch not found in ${LIBTORCH_DIR}\n"
    "Run scripts/download_libtorch.sh, or pass -DLIBTORCH_DIR=/path/to/libtorch")
endif()
find_package(Torch REQUIRED PATHS "${LIBTORCH_DIR}" NO_DEFAULT_PATH)

# ---------------------------------------------------------------------------
# System dependencies shared by the Gaussian library and the odometry
# ---------------------------------------------------------------------------
# Pin the system interpreter for catkin. It has to be a cache entry: as a plain variable it is
# lost between the nested find_package(catkin) calls of rpg_vikit on CMake 3.22.
if(NOT PYTHON_EXECUTABLE)
  set(PYTHON_EXECUTABLE /usr/bin/python3 CACHE FILEPATH "Python interpreter used by catkin" FORCE)
endif()
# spatial.h (simple-knn) includes <torch/extension.h>, which needs the Python headers.
find_package(PythonLibs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV 4.2 REQUIRED)

# ---------------------------------------------------------------------------
# In-tree third-party code
# ---------------------------------------------------------------------------
add_subdirectory(thirdparty)                        # Sophus, tinyply, simple-knn, 3dgs_lib

# Use the in-tree Sophus everywhere, never a copy that happens to be installed on the machine.
set(Sophus_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/Sophus" CACHE PATH "In-tree Sophus" FORCE)

add_subdirectory(thirdparty/rpg_vikit/vikit_common)
add_subdirectory(thirdparty/rpg_vikit/vikit_ros)

# ---------------------------------------------------------------------------
# ROS / remaining dependencies
# ---------------------------------------------------------------------------
find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  nav_msgs
  sensor_msgs
  roscpp
  rospy
  std_msgs
  pcl_ros
  tf
  eigen_conversions
  vikit_common
  vikit_ros
  cv_bridge
  image_transport
)
find_package(PCL 1.6 REQUIRED)
find_package(Sophus REQUIRED)
find_package(Boost REQUIRED COMPONENTS thread)

catkin_package(
  CATKIN_DEPENDS geometry_msgs nav_msgs roscpp rospy std_msgs cv_bridge vikit_common vikit_ros image_transport
  DEPENDS EIGEN3 PCL OpenCV Sophus
)

# ---------------------------------------------------------------------------
# Odometry + Gaussian mapping
# ---------------------------------------------------------------------------
add_definitions(-DROOT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/\")

include(ProcessorCount)
ProcessorCount(N)
message(STATUS "CPU architecture: ${CMAKE_SYSTEM_PROCESSOR}, cores: ${N}")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)" AND N GREATER 5)
  add_definitions(-DMP_EN -DMP_PROC_NUM=4)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)" AND N GREATER 3)
  math(EXPR PROC_NUM "${N} - 2")
  add_definitions(-DMP_EN -DMP_PROC_NUM=${PROC_NUM})
else()
  add_definitions(-DMP_PROC_NUM=1)
endif()

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
  ${PYTHON_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${Sophus_INCLUDE_DIRS}
)

add_library(gaussian_mapper src/gaussian_mapper.cpp src/gs_viewer.cpp)
target_link_libraries(gaussian_mapper 3dgs_lib ${TORCH_LIBRARIES} tinyply simple-knn)

add_library(voxel_map src/voxel_map.cpp)
add_library(preprocess src/preprocess.cpp)
add_library(imu_processing src/IMU_Processing.cpp)

add_library(gs_livo_core src/gs_livo.cpp)
target_include_directories(gs_livo_core PUBLIC $<TARGET_PROPERTY:3dgs_lib,INTERFACE_INCLUDE_DIRECTORIES>)

add_executable(gs_livo_node src/main.cpp)
target_link_libraries(gs_livo_node
  gs_livo_core gaussian_mapper voxel_map preprocess imu_processing
  ${catkin_LIBRARIES} ${PCL_LIBRARIES} ${PYTHON_LIBRARIES}
)
