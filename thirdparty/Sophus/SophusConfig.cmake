# Makes every find_package(Sophus) in this tree (rpg_vikit included) resolve to the in-tree target.
set(Sophus_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(Sophus_INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}")
set(Sophus_LIBRARIES Sophus)
