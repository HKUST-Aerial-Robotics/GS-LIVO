# Third-party code built in-tree, so nothing has to be installed into /usr/local.
# Torch, Eigen3, OpenCV and PythonLibs are found by the top-level CMakeLists.txt.
# rpg_vikit is added from the top-level CMakeLists.txt (it is a pair of catkin packages).

find_package(CUDAToolkit REQUIRED)
find_package(yaml-cpp REQUIRED)
find_path(GLM_INCLUDE_DIR glm/glm.hpp REQUIRED)

# --- Sophus (non-templated, commit a621ff, as required by FAST-LIVO / rpg_vikit) ---
add_library(Sophus SHARED
  Sophus/sophus/so2.cpp
  Sophus/sophus/se2.cpp
  Sophus/sophus/se3.cpp
  Sophus/sophus/so3.cpp
  Sophus/sophus/scso3.cpp
  Sophus/sophus/sim3.cpp
)
target_include_directories(Sophus PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/Sophus ${EIGEN3_INCLUDE_DIR})
# Same optimisation flags as Sophus' own Release build.
target_compile_options(Sophus PRIVATE -O3 -DNDEBUG)

# --- tinyply ---------------------------------------------------------------
add_library(tinyply SHARED tinyply/tinyply.cpp)
target_include_directories(tinyply PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/tinyply)

# --- simple-knn ------------------------------------------------------------
add_library(simple-knn STATIC
  simple-knn/simple_knn.cu
  simple-knn/spatial.cu
)
target_include_directories(simple-knn
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/simple-knn
  PRIVATE ${TORCH_INCLUDE_DIRS} ${PYTHON_INCLUDE_DIRS}
)
set_target_properties(simple-knn PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- lib3dgs (Gaussian model, rasterizer, optimizer) -----------------------
add_library(3dgs_lib SHARED
  lib3dgs/src/read_utils.cu
  lib3dgs/src/gaussian.cu
  lib3dgs/src/camera.cu
  lib3dgs/src/loss_monitor.cu
  lib3dgs/src/image.cu
  lib3dgs/src/scene.cu
  lib3dgs/src/camera_utils.cu
  lib3dgs/src/general_utils.cu
  lib3dgs/src/parameters.cu
  lib3dgs/src/rasterizer.cu
  lib3dgs/src/rasterize_points.cu
  lib3dgs/cuda_rasterizer/backward.cu
  lib3dgs/cuda_rasterizer/forward.cu
  lib3dgs/cuda_rasterizer/rasterizer_impl.cu
)
target_include_directories(3dgs_lib
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/lib3dgs/includes
    ${CMAKE_CURRENT_SOURCE_DIR}/lib3dgs/cuda_rasterizer
    ${CMAKE_CURRENT_SOURCE_DIR}/simple-knn
    ${CMAKE_CURRENT_SOURCE_DIR}/nlohmann_json
    ${TORCH_INCLUDE_DIRS}
    ${PYTHON_INCLUDE_DIRS}
  PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${GLM_INCLUDE_DIR}
)
target_link_libraries(3dgs_lib
  PRIVATE
    ${TORCH_LIBRARIES}
    CUDA::cudart
    CUDA::curand
    CUDA::cublas
    ${OpenCV_LIBS}
    simple-knn
    tinyply
    Eigen3::Eigen
    yaml-cpp
)

# nvcc does not inherit CMAKE_CXX_FLAGS: without this the host side would be built at -O0.
target_compile_options(3dgs_lib PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)

set_target_properties(simple-knn 3dgs_lib PROPERTIES
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
)
# "native" needs CMake 3.24; older versions fall back to the compiler default plus libtorch's detected arch.
if(NOT CMAKE_VERSION VERSION_LESS 3.24)
  set_target_properties(simple-knn 3dgs_lib PROPERTIES CUDA_ARCHITECTURES native)
endif()
