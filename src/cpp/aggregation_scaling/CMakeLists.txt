cmake_minimum_required(VERSION 3.16)
project(NeurIPS2026 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# =========================
# Utils library
# =========================
add_library(utils
    utils/diagrams.cpp
    utils/aggregation.cpp
    utils/hungarian.cpp
    utils/persistence.cpp
    utils/wasserstein.cpp

    utils/diagrams.hpp
    utils/aggregation.hpp
    utils/hungarian.hpp
    utils/persistence.hpp
    utils/wasserstein.hpp
    utils/io.hpp
    utils/timing.hpp
)

target_include_directories(utils PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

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
# Main executables
# =========================
add_executable(run_random_graphs
    main_random_graphs.cpp
)

target_link_libraries(run_random_graphs PRIVATE
    utils
    data
)

add_executable(run_runtime_figure
    main_runtime_figure.cpp
)

target_link_libraries(run_runtime_figure PRIVATE
    utils
    data
)

# =========================
# Tests
# =========================
add_executable(test_diagrams
    tests/test_diagrams.cpp
)

target_link_libraries(test_diagrams PRIVATE
    utils
)

add_executable(test_aggregation
    tests/test_aggregation.cpp
)

target_link_libraries(test_aggregation PRIVATE
    utils
)

add_executable(test_wasserstein
    tests/test_wasserstein.cpp
)

target_link_libraries(test_wasserstein PRIVATE
    utils
)

# =========================
# Testing
# =========================
enable_testing()

add_test(NAME diagrams_test COMMAND test_diagrams)
add_test(NAME aggregation_test COMMAND test_aggregation)
add_test(NAME wasserstein_test COMMAND test_wasserstein)