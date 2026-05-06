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

constexpr double kPi = 3.141592653589793238462643383279502884;

using EdgePair = std::pair<int, int>;

void validate_n(int n) {
    if (n < 0) {
        throw std::invalid_argument("Graph size must be nonnegative.");
    }
}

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

int even_degree_at_most(int desired, int n) {
    if (n <= 2) {
        return 0;
    }

    int degree = std::min(desired, n - 1);
    if (degree % 2 != 0) {
        --degree;
    }

    return std::max(0, degree);
}

int configuration_degree_for_n(int n) {
    if (n <= 1) {
        return 0;
    }

    int degree = std::min(kConfigurationModelDegree, n - 1);

    while (degree > 0 && (n * degree) % 2 != 0) {
        --degree;
    }

    return degree;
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

    if (n <= 1) {
        return;
    }

    const double max_average_degree = static_cast<double>(n - 1);
    const double target =
        std::min(target_average_degree, 0.95 * max_average_degree);
    const double target_edge_count = 0.5 * target * static_cast<double>(n);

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

Graph erdos_renyi(int n, uint64_t seed) {
    validate_n(n);

    std::mt19937_64 rng(seed);
    Graph graph(n);

    int generation_step = 0;

    for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
            ++generation_step;

            if (uniform_01(rng) < kErdosRenyiProbability) {
                add_generated_edge(graph, u, v, generation_step);
            }
        }
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph watts_strogatz(int n, uint64_t seed) {
    validate_n(n);

    std::mt19937_64 rng(seed);
    Graph graph(n);

    const int degree = even_degree_at_most(kWattsStrogatzDegree, n);
    if (degree == 0) {
        return graph;
    }

    const int half_k = degree / 2;

    std::vector<EdgePair> ring_edges;
    std::set<EdgePair> current_edges;

    for (int u = 0; u < n; ++u) {
        for (int offset = 1; offset <= half_k; ++offset) {
            const EdgePair edge = canonical_pair(u, (u + offset) % n);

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
                const int candidate = uniform_int(rng, 0, n - 1);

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

Graph barabasi_albert(int n, uint64_t seed) {
    validate_n(n);

    std::mt19937_64 rng(seed);
    Graph graph(n);

    if (n <= 1) {
        return graph;
    }

    const int m = std::min(kBarabasiAlbertM, n - 1);
    const int initial_size = std::min(m + 1, n);

    int generation_step = 0;

    for (int u = 0; u < initial_size; ++u) {
        for (int v = u + 1; v < initial_size; ++v) {
            ++generation_step;
            add_generated_edge(graph, u, v, generation_step);
        }
    }

    std::vector<int> degree_list;

    for (const Edge& edge : graph.get_edges()) {
        degree_list.push_back(edge.u);
        degree_list.push_back(edge.v);
    }

    for (int new_vertex = initial_size; new_vertex < n; ++new_vertex) {
        std::set<int> targets;

        if (degree_list.empty()) {
            targets.insert(uniform_int(rng, 0, new_vertex - 1));
        } else {
            while (static_cast<int>(targets.size()) < std::min(m, new_vertex)) {
                const int selected =
                    degree_list[uniform_int(rng, 0, static_cast<int>(degree_list.size()) - 1)];

                if (selected != new_vertex) {
                    targets.insert(selected);
                }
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

Graph configuration_model(int n, uint64_t seed) {
    validate_n(n);

    const int degree = configuration_degree_for_n(n);
    if (degree == 0) {
        return Graph(n);
    }

    constexpr int max_attempts = 100000;

    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        std::mt19937_64 rng(seed + static_cast<uint64_t>(attempt));

        std::vector<int> stubs;
        stubs.reserve(n * degree);

        for (int vertex = 0; vertex < n; ++vertex) {
            for (int j = 0; j < degree; ++j) {
                stubs.push_back(vertex);
            }
        }

        std::shuffle(stubs.begin(), stubs.end(), rng);

        Graph graph(n);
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

Graph stochastic_block_model(int n, uint64_t seed) {
    validate_n(n);

    std::mt19937_64 rng(seed);
    Graph graph(n);

    const int split = n / 2;
    int generation_step = 0;

    for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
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

Graph chung_lu(int n, uint64_t seed) {
    validate_n(n);

    if (n <= 1) {
        return Graph(n);
    }

    std::mt19937_64 rng(seed);

    std::vector<double> weights(n);

    for (int i = 0; i < n; ++i) {
        weights[i] = static_cast<double>(uniform_int(rng, 3, 9));
    }

    rescale_chung_lu_weights_to_average_degree(weights, kTargetAverageDegree);

    const double total_weight = std::accumulate(weights.begin(), weights.end(), 0.0);

    Graph graph(n);
    int generation_step = 0;

    for (int u = 0; u < n; ++u) {
        for (int v = u + 1; v < n; ++v) {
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

Graph kleinberg(int n, uint64_t seed) {
    validate_n(n);

    if (n <= 1) {
        return Graph(n);
    }

    std::mt19937_64 rng(seed);

    const int rows = std::max(1, static_cast<int>(std::floor(std::sqrt(static_cast<double>(n)))));
    const int cols = static_cast<int>(std::ceil(static_cast<double>(n) / rows));

    auto index = [cols](int row, int col) {
        return row * cols + col;
    };

    auto valid = [n](int vertex) {
        return vertex >= 0 && vertex < n;
    };

    auto grid_distance = [cols](int a, int b) {
        const int ar = a / cols;
        const int ac = a % cols;
        const int br = b / cols;
        const int bc = b % cols;

        return std::abs(ar - br) + std::abs(ac - bc);
    };

    Graph graph(n);
    int generation_step = 0;

    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const int vertex = index(row, col);
            if (!valid(vertex)) {
                continue;
            }

            const int down = index(row + 1, col);
            const int right = index(row, col + 1);

            if (row + 1 < rows && valid(down)) {
                ++generation_step;
                add_generated_edge(graph, vertex, down, generation_step);
            }

            if (col + 1 < cols && valid(right)) {
                ++generation_step;
                add_generated_edge(graph, vertex, right, generation_step);
            }
        }
    }

    for (int source = 0; source < n; ++source) {
        for (int draw = 0; draw < kKleinbergLongRangeEdges; ++draw) {
            ++generation_step;

            std::vector<int> candidates;
            std::vector<double> candidate_weights;

            for (int target = 0; target < n; ++target) {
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

Graph girg(int n, uint64_t seed) {
    validate_n(n);

    if (n <= 1) {
        return Graph(n);
    }

    std::mt19937_64 rng(seed);

    std::vector<double> positions(n);
    std::vector<double> weights(n);

    for (int i = 0; i < n; ++i) {
        positions[i] = uniform_01(rng);

        const double u = std::max(uniform_01(rng), 1.0e-12);
        weights[i] = std::pow(u, -1.0 / (kGirgTau - 1.0));
    }

    double low = 0.0;
    double high = 1.0;

    const double target_average_degree =
        std::min(kTargetAverageDegree, 0.95 * static_cast<double>(n - 1));

    auto expected_degree_for_scale = [&](double scale) {
        double expected_edges = 0.0;

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                const double distance =
                    std::max(torus_distance_1d(positions[i], positions[j]), 1.0 / n);
                const double ratio =
                    scale * weights[i] * weights[j] /
                    (static_cast<double>(n) * distance);
                const double probability = std::min(1.0, std::pow(ratio, kGirgAlpha));
                expected_edges += probability;
            }
        }

        return 2.0 * expected_edges / static_cast<double>(n);
    };

    while (expected_degree_for_scale(high) < target_average_degree) {
        high *= 2.0;

        if (high > 1.0e8) {
            break;
        }
    }

    for (int iteration = 0; iteration < 80; ++iteration) {
        const double mid = 0.5 * (low + high);

        if (expected_degree_for_scale(mid) < target_average_degree) {
            low = mid;
        } else {
            high = mid;
        }
    }

    const double scale = 0.5 * (low + high);

    Graph graph(n);
    int generation_step = 0;

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            ++generation_step;

            const double distance =
                std::max(torus_distance_1d(positions[i], positions[j]), 1.0 / n);
            const double ratio =
                scale * weights[i] * weights[j] /
                (static_cast<double>(n) * distance);
            const double probability = std::min(1.0, std::pow(ratio, kGirgAlpha));

            if (uniform_01(rng) < probability) {
                add_generated_edge(graph, i, j, generation_step);
            }
        }
    }

    normalize_edge_times_by_generation_step(graph);
    return graph;
}

Graph hyperbolic_random_graph(int n, uint64_t seed) {
    validate_n(n);

    if (n <= 1) {
        return Graph(n);
    }

    std::mt19937_64 rng(seed);

    const double radius = 2.0 * std::log(static_cast<double>(std::max(n, 2)));

    std::vector<double> radial(n);
    std::vector<double> angular(n);

    for (int i = 0; i < n; ++i) {
        angular[i] = 2.0 * kPi * uniform_01(rng);
        radial[i] = radius * std::sqrt(uniform_01(rng));
    }

    std::vector<std::vector<double>> distances(n, std::vector<double>(n, 0.0));

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            distances[i][j] =
                hyperbolic_distance(radial[i], angular[i], radial[j], angular[j]);
            distances[j][i] = distances[i][j];
        }
    }

    const double target_average_degree =
        std::min(kTargetAverageDegree, 0.95 * static_cast<double>(n - 1));

    auto expected_degree_for_threshold = [&](double threshold) {
        double expected_edges = 0.0;

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                const double probability =
                    1.0 /
                    (1.0 + std::exp((distances[i][j] - threshold) / kHyperbolicTemperature));
                expected_edges += probability;
            }
        }

        return 2.0 * expected_edges / static_cast<double>(n);
    };

    double low = 0.0;
    double high = 4.0 * radius;

    for (int iteration = 0; iteration < 80; ++iteration) {
        const double mid = 0.5 * (low + high);

        if (expected_degree_for_threshold(mid) < target_average_degree) {
            low = mid;
        } else {
            high = mid;
        }
    }

    const double threshold = 0.5 * (low + high);

    Graph graph(n);
    int generation_step = 0;

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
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

Graph ergm_edge_triangle(int n, uint64_t seed) {
    validate_n(n);

    if (n <= 1) {
        return Graph(n);
    }

    std::mt19937_64 rng(seed);

    std::set<EdgePair> present_edges;
    std::map<EdgePair, int> first_add_step;

    auto edge_present = [&](int u, int v) {
        return present_edges.find(canonical_pair(u, v)) != present_edges.end();
    };

    auto common_neighbors = [&](int u, int v) {
        int count = 0;

        for (int w = 0; w < n; ++w) {
            if (w == u || w == v) {
                continue;
            }

            if (edge_present(u, w) && edge_present(v, w)) {
                ++count;
            }
        }

        return count;
    };

    const int steps = std::max(
        1,
        static_cast<int>(
            std::round(
                static_cast<double>(kErgmSteps) *
                static_cast<double>(n) *
                static_cast<double>(n) /
                static_cast<double>(kRandomGraphVertexCount * kRandomGraphVertexCount)
            )
        )
    );

    for (int generation_step = 1; generation_step <= steps; ++generation_step) {
        int u = uniform_int(rng, 0, n - 1);
        int v = uniform_int(rng, 0, n - 1);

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

    Graph graph(n);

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

Graph erdos_renyi_50(uint64_t seed) {
    return erdos_renyi(kRandomGraphVertexCount, seed);
}

Graph watts_strogatz_50(uint64_t seed) {
    return watts_strogatz(kRandomGraphVertexCount, seed);
}

Graph barabasi_albert_50(uint64_t seed) {
    return barabasi_albert(kRandomGraphVertexCount, seed);
}

Graph configuration_model_50(uint64_t seed) {
    return configuration_model(kRandomGraphVertexCount, seed);
}

Graph stochastic_block_model_50(uint64_t seed) {
    return stochastic_block_model(kRandomGraphVertexCount, seed);
}

Graph chung_lu_50(uint64_t seed) {
    return chung_lu(kRandomGraphVertexCount, seed);
}

Graph kleinberg_50(uint64_t seed) {
    return kleinberg(kRandomGraphVertexCount, seed);
}

Graph girg_50(uint64_t seed) {
    return girg(kRandomGraphVertexCount, seed);
}

Graph hyperbolic_random_graph_50(uint64_t seed) {
    return hyperbolic_random_graph(kRandomGraphVertexCount, seed);
}

Graph ergm_edge_triangle_50(uint64_t seed) {
    return ergm_edge_triangle(kRandomGraphVertexCount, seed);
}

std::vector<std::pair<std::string, SizedGraphGenerator>> all_sized_random_graph_models() {
    return {
        {"Erdos-Renyi", erdos_renyi},
        {"Watts-Strogatz", watts_strogatz},
        {"Barabasi-Albert", barabasi_albert},
        {"Configuration-Model", configuration_model},
        {"Stochastic-Block-Model", stochastic_block_model},
        {"Chung-Lu", chung_lu},
        {"Kleinberg-Small-World", kleinberg},
        {"GIRG", girg},
        {"Hyperbolic-Random-Graph", hyperbolic_random_graph},
        {"ERGM", ergm_edge_triangle}
    };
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