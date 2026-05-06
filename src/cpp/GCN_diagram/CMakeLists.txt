cmake_minimum_required(VERSION 3.20)

project(GCNDiagram LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# =========================
# Data library
# =========================
add_library(data
    data/graph.cpp
    data/random_graph_models.cpp

    data/graph.hpp
    data/random_graph_models.hpp
)

target_include_directories(data PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# =========================
# Utils library
# =========================
add_library(utils
    utils/aggregation.cpp
    utils/diagrams.cpp
    utils/hungarian.cpp
    utils/persistence.cpp
    utils/wasserstein.cpp

    utils/aggregation.hpp
    utils/diagrams.hpp
    utils/hungarian.hpp
    utils/io.hpp
    utils/persistence.hpp
    utils/timing.hpp
    utils/wasserstein.hpp
)

target_include_directories(utils PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(utils PUBLIC
    data
)

# =========================
# Main executable
# =========================
add_executable(run_GCN_diagram
    main_GCN_diagram.cpp
)

target_link_libraries(run_GCN_diagram PRIVATE
    data
    utils
)

# =========================
# Tests
# =========================
add_executable(test_wasserstein
    tests/test_wasserstein.cpp
)

target_link_libraries(test_wasserstein PRIVATE
    data
    utils
)

# =========================
# Testing
# =========================
enable_testing()

add_test(NAME wasserstein_test COMMAND test_wasserstein)