#ifndef VPD_RANDOM_GRAPH_MODELS_HPP
#define VPD_RANDOM_GRAPH_MODELS_HPP

#include "graph.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace vpd {

using GraphGenerator = std::function<Graph(uint64_t)>;
using SizedGraphGenerator = std::function<Graph(int, uint64_t)>;

constexpr int kRandomGraphVertexCount = 50;

constexpr double kTargetAverageDegree = 4.0;

constexpr double kErdosRenyiProbability = 0.10;

constexpr int kWattsStrogatzDegree = 4;
constexpr double kWattsStrogatzBeta = 0.1;

constexpr int kBarabasiAlbertM = 2;

constexpr int kConfigurationModelDegree = 4;

constexpr double kStochasticBlockPIn = 0.22;
constexpr double kStochasticBlockPOut = 0.04;

constexpr int kKleinbergLongRangeEdges = 1;
constexpr double kKleinbergAlpha = 2.0;

constexpr double kGirgTau = 2.5;
constexpr double kGirgAlpha = 2.0;

constexpr double kHyperbolicTemperature = 0.5;

constexpr double kErgmThetaEdge = -1.5;
constexpr double kErgmThetaTriangle = 0.1;
constexpr int kErgmSteps = 3000;

Graph erdos_renyi(int n, uint64_t seed);
Graph watts_strogatz(int n, uint64_t seed);
Graph barabasi_albert(int n, uint64_t seed);
Graph configuration_model(int n, uint64_t seed);
Graph stochastic_block_model(int n, uint64_t seed);
Graph chung_lu(int n, uint64_t seed);
Graph kleinberg(int n, uint64_t seed);
Graph girg(int n, uint64_t seed);
Graph hyperbolic_random_graph(int n, uint64_t seed);
Graph ergm_edge_triangle(int n, uint64_t seed);

Graph erdos_renyi_50(uint64_t seed);
Graph watts_strogatz_50(uint64_t seed);
Graph barabasi_albert_50(uint64_t seed);
Graph configuration_model_50(uint64_t seed);
Graph stochastic_block_model_50(uint64_t seed);
Graph chung_lu_50(uint64_t seed);
Graph kleinberg_50(uint64_t seed);
Graph girg_50(uint64_t seed);
Graph hyperbolic_random_graph_50(uint64_t seed);
Graph ergm_edge_triangle_50(uint64_t seed);

std::vector<std::pair<std::string, SizedGraphGenerator>> all_sized_random_graph_models();
std::vector<std::pair<std::string, GraphGenerator>> all_random_graph_models();

void normalize_edge_times_by_generation_step(Graph& graph);

}  // namespace vpd

#endif