cmake_minimum_required(VERSION 3.20)
project(SimulatorMScThesis LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(SIM_ENABLE_PLOTTING "Build the plots (Matplot++, needs gnuplot at runtime)" ON)

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# ---- Dependencies: use installed packages if present, otherwise download ------------------------
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
  set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(eigen)
endif()

find_package(nlohmann_json 3.9 QUIET)
if(NOT TARGET nlohmann_json::nlohmann_json)
  FetchContent_Declare(json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
  FetchContent_MakeAvailable(json)
endif()

if(SIM_ENABLE_PLOTTING)
  find_package(Matplot++ QUIET)
  if(NOT TARGET Matplot++::matplot)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(BUILD_INSTALLER OFF CACHE BOOL "" FORCE)
    set(BUILD_PACKAGE OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(matplotplusplus
      GIT_REPOSITORY https://github.com/alandefreitas/matplotplusplus.git
      GIT_TAG v1.2.1
      GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(matplotplusplus)
  endif()
endif()

# ---- Simulation core -----------------------------------------------------------------------------
add_library(sim_core STATIC
  src/beacons/beacon.cpp
  src/beacons/min.cpp
  src/beacons/path_tree.cpp
  src/beacons/range_sensor.cpp
  src/beacons/scs.cpp
  src/deployment/deployment_fsm.cpp
  src/deployment/deployment_helpers.cpp
  src/deployment/exploration_strategy.cpp
  src/deployment/following_strategy.cpp
  src/scene.cpp
  src/simulation.cpp)
target_include_directories(sim_core PUBLIC src)
target_link_libraries(sim_core PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json)
if(MSVC)
  target_compile_options(sim_core PUBLIC /W4 /utf-8)
else()
  target_compile_options(sim_core PUBLIC -Wall -Wextra)
endif()

# ---- Executables (same names as the Python scripts) -------------------------------------------
foreach(app run_1D run_2D repeat_deployment compare_uniformity)
  add_executable(${app} src/apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE sim_core)
  if(SIM_ENABLE_PLOTTING)
    target_sources(${app} PRIVATE src/plotting.cpp)
    target_compile_definitions(${app} PRIVATE SIM_ENABLE_PLOTTING)
    target_link_libraries(${app} PRIVATE Matplot++::matplot)
  endif()
endforeach()
