#include "random_graph_models.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace vpd {

namespace {

constexpr int kN = kRandomGraphVertexCount;
constexpr double kPi = 3.141592653589793238462643383279502884;

static_assert(kN >= 2, "Random graph vertex count must be at least 2.");
static_assert(kWattsStrogatzDegree > 0, "Watts-Strogatz degree must be positive.");
static_assert(kWattsStrogatzDegree % 2 == 0, "Watts-Strogatz degree must be even.");
static_assert(kWattsStrogatzDegree < kN, "Watts-Strogatz degree must be less than N.");
static_assert(kBarabasiAlbertM >= 1, "Barabasi-Albert m must be positive.");
static_assert(kBarabasiAlbertM + 1 < kN, "Barabasi-Albert initial clique must fit in N.");
static_assert(kConfigurationModelDegree >= 1, "Configuration-model degree must be positive.");
static_assert((kRandomGraphVertexCount * kConfigurationModelDegree) % 2 == 0,
              "Configuration-model total number of stubs must be even.");
static_assert(kConfigurationModelDegree < kRandomGraphVertexCount,
              "Configuration-model degree must be less than N.");
static_assert(kKleinbergRows * kKleinbergCols == kRandomGraphVertexCount,
              "Kleinberg grid dimensions must multiply to kRandomGraphVertexCount.");

using EdgePair = std::pair<int, int>;

EdgePair canonical_pair(int u, int v) {
    if (u == v) {
        throw std::invalid_argument("Self-loop attempted in random graph generator.");
    }
    if (u > v) {
        std::swap(u, v);
    }
    return {u, v};
}

double uniform_01(std::mt19937_64& rng) {
    return std::uniform_real_distribution<double>(0.0, 1.0)(rng);
}

int uniform_int(std::mt19937_64& rng, int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(rng);
}

void add_generated_edge(Graph& graph, int u, int v, int step) {
    if (u == v) {
        return;
    }
    if (!graph.has_edge(u, v)) {
        graph.add_edge(u, v, step, 0.0);
    }
}

double torus_distance_1d(double x, double y) {
    const double diff = std::abs(x - y);
    return std::min(diff, 1.0 - diff);
}

double hyperbolic_distance(double r1, double theta1, double r2, double theta2) {
    double angular = std::abs(theta1 - theta2);
    angular = std::min(angular, 2.0 * kPi - angular);

    const double argument =
        std::cosh(r1) * std::cosh(r2) -
        std::sinh(r1) * std::sinh(r2) * std::cos(angular);

    return std::acosh(std::max(1.0, argument));
}

double expected_edge_count_chung_lu(const std::vector<double>& weights) {
    const double total_weight = std::accumulate(weights.begin(), weights.end(), 0.0);

    if (total_weight <= 0.0) {
        throw std::invalid_argument("Chung-Lu weights must have positive total weight.");
    }

    double expected_edges = 0.0;

    for (int i = 0; i < static_cast<int>(weights.size()); ++i) {
        for (int j = i + 1; j < static_cast<int>(weights.size()); ++j) {
            expected_edges += std::min(weights[i] * weights[j] / total_weight, 1.0);
        }
    }

    return expected_edges;
}

void rescale_chung_lu_weights_to_average_degree(
    std::vector<double>& weights,
    double target_average_degree
) {
    const int n = static_cast<int>(weights.size());

    if (n == 0) {
        return;
    }

    const double target_edge_count = 0.5 * target_average_degree * static_cast<double>(n);

    double low = 0.0;
    double high = 1.0;

    auto expected_edges_at_scale = [&](double scale) {
        std::vector<double> scaled = weights;
        for (double& value : scaled) {
            value *= scale;
        }
        return expected_edge_count_chung_lu(scaled);
    };

    while (expected_edges_at_scale(high) < target_edge_count) {
        high *= 2.0;
        if (high > 1.0e8) {
            break;
        }
    }

    for (int iteration = 0; iteration < 80; ++iteration) {
        const double mid = 0.5 * (low + high);
        if (expected_edges_at_scale(mid) < target_edge_count) {
            low = mid;
        } else {
            high = mid;
        }
    }

    const double scale = 0.5 * (low + high);

    for (double& value : weights) {
        value *= scale;
    }
}

}  // namespace

void normalize_edge_times_by_generation_step(Graph& graph) {
    std::vector<Edge>& edges = graph.mutable_edges();

    if (edges.empty()) {
        return;
    }

    int max_step = 0;

    for (const Edge& edge : edges) {
        if (edge.step <= 0) {
            throw std::invalid_argument("All generated edges must have positive insertion steps.");
        }

        max_step = std::max(max_step, edge.step);
    }

    if (max_step <= 0) {
        throw std::logic_error("Invalid maximum generation step.");
    }

    for (Edge& edge : edges) {
        edge.time = static_cast<double>(edge.step) / static_cast<double>(max_step);
    }

    std::sort(
        edges.begin(),
        edges.end(),
        [](const Edge& first, const Edge& second) {
            return std::tie(first.time, first.step, first.u, first.v) <
                   std::tie(second.time, second.step, second.u, second.v);
        }
    );
}

Graph erdos_renyi_50(uint64_t seed) {
    std::mt19937_64 rng(seed);
    Graph graph(kN);

    int generation_step = 0;

    for (int u = 0; u < kN; ++u) {
        for (int v = u + 1; v < kN; ++v) {
            ++generation_step;

            if (uniform_01(rng) < kErdosRenyiProbability) {
                add_generated_edge(graph, u, v, generation_step);
            }
        }
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph watts_strogatz_50(uint64_t seed) {
    std::mt19937_64 rng(seed);
    Graph graph(kN);

    constexpr int half_k = kWattsStrogatzDegree / 2;

    std::vector<EdgePair> ring_edges;
    std::set<EdgePair> current_edges;

    for (int u = 0; u < kN; ++u) {
        for (int offset = 1; offset <= half_k; ++offset) {
            const EdgePair edge = canonical_pair(u, (u + offset) % kN);

            if (current_edges.insert(edge).second) {
                ring_edges.push_back(edge);
            }
        }
    }

    int generation_step = 0;

    for (const EdgePair& original_edge : ring_edges) {
        ++generation_step;

        const int u = original_edge.first;
        EdgePair final_edge = original_edge;

        if (uniform_01(rng) < kWattsStrogatzBeta) {
            current_edges.erase(original_edge);

            bool rewired = false;

            for (int attempt = 0; attempt < 1000; ++attempt) {
                const int candidate = uniform_int(rng, 0, kN - 1);

                if (candidate == u) {
                    continue;
                }

                const EdgePair candidate_edge = canonical_pair(u, candidate);

                if (current_edges.find(candidate_edge) == current_edges.end()) {
                    final_edge = candidate_edge;
                    rewired = true;
                    break;
                }
            }

            if (!rewired) {
                final_edge = original_edge;
            }

            current_edges.insert(final_edge);
        }

        add_generated_edge(graph, final_edge.first, final_edge.second, generation_step);
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph barabasi_albert_50(uint64_t seed) {
    std::mt19937_64 rng(seed);
    Graph graph(kN);

    constexpr int m = kBarabasiAlbertM;
    int generation_step = 0;

    for (int u = 0; u < m + 1; ++u) {
        for (int v = u + 1; v < m + 1; ++v) {
            ++generation_step;
            add_generated_edge(graph, u, v, generation_step);
        }
    }

    std::vector<int> degree_list;

    for (const Edge& edge : graph.get_edges()) {
        degree_list.push_back(edge.u);
        degree_list.push_back(edge.v);
    }

    for (int new_vertex = m + 1; new_vertex < kN; ++new_vertex) {
        std::set<int> targets;

        while (static_cast<int>(targets.size()) < m) {
            const int selected =
                degree_list[uniform_int(rng, 0, static_cast<int>(degree_list.size()) - 1)];

            if (selected != new_vertex) {
                targets.insert(selected);
            }
        }

        for (int target : targets) {
            ++generation_step;
            add_generated_edge(graph, new_vertex, target, generation_step);
            degree_list.push_back(new_vertex);
            degree_list.push_back(target);
        }
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph configuration_model_50(uint64_t seed) {
    constexpr int degree = kConfigurationModelDegree;
    constexpr int max_attempts = 100000;

    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        std::mt19937_64 rng(seed + static_cast<uint64_t>(attempt));

        std::vector<int> stubs;
        stubs.reserve(kN * degree);

        for (int vertex = 0; vertex < kN; ++vertex) {
            for (int j = 0; j < degree; ++j) {
                stubs.push_back(vertex);
            }
        }

        std::shuffle(stubs.begin(), stubs.end(), rng);

        Graph graph(kN);
        bool valid = true;
        int generation_step = 0;

        for (std::size_t i = 0; i < stubs.size(); i += 2) {
            const int u = stubs[i];
            const int v = stubs[i + 1];

            ++generation_step;

            if (u == v || graph.has_edge(u, v)) {
                valid = false;
                break;
            }

            add_generated_edge(graph, u, v, generation_step);
        }

        if (valid) {
            normalize_edge_times_by_generation_step(graph);
            return graph;
        }
    }

    throw std::runtime_error("Failed to sample a simple configuration-model graph.");
}

Graph stochastic_block_model_50(uint64_t seed) {
    std::mt19937_64 rng(seed);
    Graph graph(kN);

    const int split = kN / 2;
    int generation_step = 0;

    for (int u = 0; u < kN; ++u) {
        for (int v = u + 1; v < kN; ++v) {
            ++generation_step;

            const bool same_block = (u < split && v < split) || (u >= split && v >= split);
            const double probability = same_block ? kStochasticBlockPIn : kStochasticBlockPOut;

            if (uniform_01(rng) < probability) {
                add_generated_edge(graph, u, v, generation_step);
            }
        }
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph chung_lu_50(uint64_t seed) {
    std::mt19937_64 rng(seed);

    std::vector<double> weights(kN);

    for (int i = 0; i < kN; ++i) {
        weights[i] = static_cast<double>(uniform_int(rng, 3, 9));
    }

    rescale_chung_lu_weights_to_average_degree(weights, kTargetAverageDegree);

    const double total_weight = std::accumulate(weights.begin(), weights.end(), 0.0);

    if (total_weight <= 0.0) {
        throw std::logic_error("Chung-Lu weights have nonpositive total weight after rescaling.");
    }

    Graph graph(kN);
    int generation_step = 0;

    for (int u = 0; u < kN; ++u) {
        for (int v = u + 1; v < kN; ++v) {
            ++generation_step;

            const double probability = std::min(weights[u] * weights[v] / total_weight, 1.0);

            if (uniform_01(rng) < probability) {
                add_generated_edge(graph, u, v, generation_step);
            }
        }
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph kleinberg_50(uint64_t seed) {
    std::mt19937_64 rng(seed);

    constexpr int rows = kKleinbergRows;
    constexpr int cols = kKleinbergCols;

    auto index = [cols](int row, int col) {
        return row * cols + col;
    };

    auto grid_distance = [cols](int a, int b) {
        const int ar = a / cols;
        const int ac = a % cols;
        const int br = b / cols;
        const int bc = b % cols;

        return std::abs(ar - br) + std::abs(ac - bc);
    };

    Graph graph(kN);
    int generation_step = 0;

    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const int vertex = index(row, col);

            if (row + 1 < rows) {
                ++generation_step;
                add_generated_edge(graph, vertex, index(row + 1, col), generation_step);
            }

            if (col + 1 < cols) {
                ++generation_step;
                add_generated_edge(graph, vertex, index(row, col + 1), generation_step);
            }
        }
    }

    for (int source = 0; source < kN; ++source) {
        for (int draw = 0; draw < kKleinbergLongRangeEdges; ++draw) {
            ++generation_step;

            std::vector<int> candidates;
            std::vector<double> candidate_weights;

            for (int target = 0; target < kN; ++target) {
                if (source == target || graph.has_edge(source, target)) {
                    continue;
                }

                const int distance_value = grid_distance(source, target);

                if (distance_value <= 0) {
                    continue;
                }

                candidates.push_back(target);
                candidate_weights.push_back(
                    std::pow(static_cast<double>(distance_value), -kKleinbergAlpha)
                );
            }

            if (candidates.empty()) {
                continue;
            }

            std::discrete_distribution<int> distribution(
                candidate_weights.begin(),
                candidate_weights.end()
            );

            const int target = candidates[distribution(rng)];
            add_generated_edge(graph, source, target, generation_step);
        }
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph girg_50(uint64_t seed) {
    std::mt19937_64 rng(seed);

    std::vector<double> positions(kN);
    std::vector<double> weights(kN);

    for (int i = 0; i < kN; ++i) {
        positions[i] = uniform_01(rng);

        const double u = std::max(uniform_01(rng), 1.0e-12);
        weights[i] = std::pow(u, -1.0 / (kGirgTau - 1.0));
    }

    double low = 0.0;
    double high = 1.0;

    auto expected_degree_for_scale = [&](double scale) {
        double expected_edges = 0.0;

        for (int i = 0; i < kN; ++i) {
            for (int j = i + 1; j < kN; ++j) {
                const double distance =
                    std::max(torus_distance_1d(positions[i], positions[j]), 1.0 / kN);
                const double ratio =
                    scale * weights[i] * weights[j] /
                    (static_cast<double>(kN) * distance);
                const double probability = std::min(1.0, std::pow(ratio, kGirgAlpha));
                expected_edges += probability;
            }
        }

        return 2.0 * expected_edges / static_cast<double>(kN);
    };

    while (expected_degree_for_scale(high) < kTargetAverageDegree) {
        high *= 2.0;

        if (high > 1.0e8) {
            break;
        }
    }

    for (int iteration = 0; iteration < 80; ++iteration) {
        const double mid = 0.5 * (low + high);

        if (expected_degree_for_scale(mid) < kTargetAverageDegree) {
            low = mid;
        } else {
            high = mid;
        }
    }

    const double scale = 0.5 * (low + high);

    Graph graph(kN);
    int generation_step = 0;

    for (int i = 0; i < kN; ++i) {
        for (int j = i + 1; j < kN; ++j) {
            ++generation_step;

            const double distance =
                std::max(torus_distance_1d(positions[i], positions[j]), 1.0 / kN);
            const double ratio =
                scale * weights[i] * weights[j] /
                (static_cast<double>(kN) * distance);
            const double probability = std::min(1.0, std::pow(ratio, kGirgAlpha));

            if (uniform_01(rng) < probability) {
                add_generated_edge(graph, i, j, generation_step);
            }
        }
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph hyperbolic_random_graph_50(uint64_t seed) {
    std::mt19937_64 rng(seed);

    const double radius = 2.0 * std::log(static_cast<double>(kN));

    std::vector<double> radial(kN);
    std::vector<double> angular(kN);

    for (int i = 0; i < kN; ++i) {
        angular[i] = 2.0 * kPi * uniform_01(rng);
        radial[i] = radius * std::sqrt(uniform_01(rng));
    }

    std::vector<std::vector<double>> distances(kN, std::vector<double>(kN, 0.0));

    for (int i = 0; i < kN; ++i) {
        for (int j = i + 1; j < kN; ++j) {
            distances[i][j] =
                hyperbolic_distance(radial[i], angular[i], radial[j], angular[j]);
            distances[j][i] = distances[i][j];
        }
    }

    auto expected_degree_for_threshold = [&](double threshold) {
        double expected_edges = 0.0;

        for (int i = 0; i < kN; ++i) {
            for (int j = i + 1; j < kN; ++j) {
                const double probability =
                    1.0 /
                    (1.0 + std::exp((distances[i][j] - threshold) / kHyperbolicTemperature));
                expected_edges += probability;
            }
        }

        return 2.0 * expected_edges / static_cast<double>(kN);
    };

    double low = 0.0;
    double high = 4.0 * radius;

    for (int iteration = 0; iteration < 80; ++iteration) {
        const double mid = 0.5 * (low + high);

        if (expected_degree_for_threshold(mid) < kTargetAverageDegree) {
            low = mid;
        } else {
            high = mid;
        }
    }

    const double threshold = 0.5 * (low + high);

    Graph graph(kN);
    int generation_step = 0;

    for (int i = 0; i < kN; ++i) {
        for (int j = i + 1; j < kN; ++j) {
            ++generation_step;

            const double probability =
                1.0 /
                (1.0 + std::exp((distances[i][j] - threshold) / kHyperbolicTemperature));

            if (uniform_01(rng) < probability) {
                add_generated_edge(graph, i, j, generation_step);
            }
        }
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph ergm_edge_triangle_50(uint64_t seed) {
    std::mt19937_64 rng(seed);

    std::set<EdgePair> present_edges;
    std::map<EdgePair, int> first_add_step;

    auto edge_present = [&](int u, int v) {
        return present_edges.find(canonical_pair(u, v)) != present_edges.end();
    };

    auto common_neighbors = [&](int u, int v) {
        int count = 0;

        for (int w = 0; w < kN; ++w) {
            if (w == u || w == v) {
                continue;
            }

            if (edge_present(u, w) && edge_present(v, w)) {
                ++count;
            }
        }

        return count;
    };

    for (int generation_step = 1; generation_step <= kErgmSteps; ++generation_step) {
        int u = uniform_int(rng, 0, kN - 1);
        int v = uniform_int(rng, 0, kN - 1);

        if (u == v) {
            --generation_step;
            continue;
        }

        const EdgePair edge = canonical_pair(u, v);
        const bool currently_present = present_edges.find(edge) != present_edges.end();

        const int triangle_change = common_neighbors(edge.first, edge.second);
        const double delta =
            currently_present
                ? -(kErgmThetaEdge + kErgmThetaTriangle * static_cast<double>(triangle_change))
                :  (kErgmThetaEdge + kErgmThetaTriangle * static_cast<double>(triangle_change));

        const double accept_probability = std::min(1.0, std::exp(delta));

        if (uniform_01(rng) < accept_probability) {
            if (currently_present) {
                present_edges.erase(edge);
            } else {
                present_edges.insert(edge);

                if (first_add_step.find(edge) == first_add_step.end()) {
                    first_add_step[edge] = generation_step;
                }
            }
        }
    }

    Graph graph(kN);

    for (const EdgePair& edge : present_edges) {
        auto it = first_add_step.find(edge);

        if (it == first_add_step.end()) {
            throw std::logic_error("ERGM present edge has no first insertion step.");
        }

        graph.add_edge(edge.first, edge.second, it->second, 0.0);
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

std::vector<std::pair<std::string, GraphGenerator>> all_random_graph_models() {
    return {
        {"Erdos-Renyi", erdos_renyi_50},
        {"Watts-Strogatz", watts_strogatz_50},
        {"Barabasi-Albert", barabasi_albert_50},
        {"Configuration-Model", configuration_model_50},
        {"Stochastic-Block-Model", stochastic_block_model_50},
        {"Chung-Lu", chung_lu_50},
        {"Kleinberg-Small-World", kleinberg_50},
        {"GIRG", girg_50},
        {"Hyperbolic-Random-Graph", hyperbolic_random_graph_50},
        {"ERGM", ergm_edge_triangle_50}
    };
}

}  // namespace vpd