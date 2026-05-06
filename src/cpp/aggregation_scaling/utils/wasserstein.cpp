#include "wasserstein.hpp"

#include "hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace vpd {

namespace {

constexpr double kFlowTolerance = 1.0e-12;
constexpr double kBalanceTolerance = 1.0e-9;

bool is_nonnegative_coefficient(double value) {
    return is_finite(value) && value >= -coefficient_tolerance();
}

double positive_part(double value) {
    return value > coefficient_tolerance() ? value : 0.0;
}

double negative_part(double value) {
    return value < -coefficient_tolerance() ? -value : 0.0;
}

Atom2PairKey symmetric_atom2_key(const Atom2& first, const Atom2& second) {
    if (second < first) {
        return Atom2PairKey(second, first);
    }

    return Atom2PairKey(first, second);
}

std::vector<Atom1> expanded_atom1_support(const PD1& diagram) {
    std::vector<Atom1> atoms;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (!is_nonnegative_coefficient(coefficient)) {
            throw std::invalid_argument("PD1 coefficients must be nonnegative.");
        }

        const double rounded = std::round(coefficient);

        if (std::abs(coefficient - rounded) > coefficient_tolerance()) {
            throw std::invalid_argument("PD1 coefficients must be integer multiplicities.");
        }

        for (int k = 0; k < static_cast<int>(rounded); ++k) {
            atoms.push_back(atom);
        }
    }

    return atoms;
}

std::vector<Atom2> expanded_atom2_support(const PD2& diagram) {
    std::vector<Atom2> atoms;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (!is_nonnegative_coefficient(coefficient)) {
            throw std::invalid_argument("PD2 coefficients must be nonnegative.");
        }

        const double rounded = std::round(coefficient);

        if (std::abs(coefficient - rounded) > coefficient_tolerance()) {
            throw std::invalid_argument("PD2 coefficients must be integer multiplicities.");
        }

        for (int k = 0; k < static_cast<int>(rounded); ++k) {
            atoms.push_back(atom);
        }
    }

    return atoms;
}

double assign_from_atom1_costs(
    const std::vector<Atom1>& left_atoms,
    const std::vector<Atom1>& right_atoms
) {
    const std::size_t m = left_atoms.size();
    const std::size_t ell = right_atoms.size();

    if (m == 0 && ell == 0) {
        return 0.0;
    }

    std::vector<std::vector<double>> off(m, std::vector<double>(ell, 0.0));
    std::vector<double> left_diag(m, 0.0);
    std::vector<double> right_diag(ell, 0.0);

    for (std::size_t i = 0; i < m; ++i) {
        left_diag[i] = atom1_diagonal_distance(left_atoms[i]);
    }

    for (std::size_t j = 0; j < ell; ++j) {
        right_diag[j] = atom1_diagonal_distance(right_atoms[j]);
    }

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < ell; ++j) {
            off[i][j] = atom1_strengthened_distance(left_atoms[i], right_atoms[j]);
        }
    }

    const std::vector<std::vector<double>> cost =
        make_square_cost_matrix(off, left_diag, right_diag);

    HungarianSolver solver;
    return solver.solve_min_cost(cost);
}

double assign_from_atom2_costs_naive(
    const std::vector<Atom2>& left_atoms,
    const std::vector<Atom2>& right_atoms
) {
    const std::size_t m = left_atoms.size();
    const std::size_t ell = right_atoms.size();

    if (m == 0 && ell == 0) {
        return 0.0;
    }

    std::vector<std::vector<double>> off(m, std::vector<double>(ell, 0.0));
    std::vector<double> left_diag(m, 0.0);
    std::vector<double> right_diag(ell, 0.0);

    for (std::size_t i = 0; i < m; ++i) {
        left_diag[i] = atom2_diagonal_distance_naive(left_atoms[i]);
    }

    for (std::size_t j = 0; j < ell; ++j) {
        right_diag[j] = atom2_diagonal_distance_naive(right_atoms[j]);
    }

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < ell; ++j) {
            off[i][j] = atom2_strengthened_distance_naive(left_atoms[i], right_atoms[j]);
        }
    }

    const std::vector<std::vector<double>> cost =
        make_square_cost_matrix(off, left_diag, right_diag);

    HungarianSolver solver;
    return solver.solve_min_cost(cost);
}

double assign_from_atom2_costs_certified(
    const std::vector<Atom2>& left_atoms,
    const std::vector<Atom2>& right_atoms,
    WassersteinMemo& memo
) {
    const std::size_t m = left_atoms.size();
    const std::size_t ell = right_atoms.size();

    if (m == 0 && ell == 0) {
        return 0.0;
    }

    std::vector<std::vector<double>> off(m, std::vector<double>(ell, 0.0));
    std::vector<double> left_diag(m, 0.0);
    std::vector<double> right_diag(ell, 0.0);

    for (std::size_t i = 0; i < m; ++i) {
        left_diag[i] = atom2_diagonal_distance_certified(left_atoms[i], memo);
    }

    for (std::size_t j = 0; j < ell; ++j) {
        right_diag[j] = atom2_diagonal_distance_certified(right_atoms[j], memo);
    }

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < ell; ++j) {
            off[i][j] = atom2_strengthened_distance_certified(left_atoms[i], right_atoms[j], memo);
        }
    }

    const std::vector<std::vector<double>> cost =
        make_square_cost_matrix(off, left_diag, right_diag);

    HungarianSolver solver;
    return solver.solve_min_cost(cost);
}

struct TransportNode {
    bool is_basepoint{};
    Atom2 atom{};

    static TransportNode basepoint() {
        TransportNode node;
        node.is_basepoint = true;
        return node;
    }

    static TransportNode from_atom(const Atom2& atom_value) {
        TransportNode node;
        node.is_basepoint = false;
        node.atom = atom_value;
        return node;
    }
};

struct FlowEdge {
    int to{};
    int rev{};
    double capacity{};
    double cost{};
};

class MinCostFlow {
public:
    explicit MinCostFlow(int vertex_count) : graph_(vertex_count) {}

    void add_edge(int from, int to, double capacity, double cost) {
        if (!is_finite(capacity) || capacity < -kFlowTolerance || !is_finite(cost) || cost < -kFlowTolerance) {
            throw std::invalid_argument("Invalid min-cost-flow edge.");
        }

        if (capacity <= kFlowTolerance) {
            return;
        }

        FlowEdge forward{to, static_cast<int>(graph_[to].size()), capacity, cost};
        FlowEdge reverse{from, static_cast<int>(graph_[from].size()), 0.0, -cost};

        graph_[from].push_back(forward);
        graph_[to].push_back(reverse);
    }

    double min_cost(int source, int sink, double required_flow) {
        if (!is_finite(required_flow) || required_flow < -kFlowTolerance) {
            throw std::invalid_argument("Required flow must be finite and nonnegative.");
        }

        if (required_flow <= kFlowTolerance) {
            return 0.0;
        }

        double sent = 0.0;
        double total_cost = 0.0;
        const int n = static_cast<int>(graph_.size());

        while (sent + kFlowTolerance < required_flow) {
            std::vector<double> dist(n, std::numeric_limits<double>::infinity());
            std::vector<int> parent_vertex(n, -1);
            std::vector<int> parent_edge(n, -1);
            std::vector<bool> in_queue(n, false);

            std::queue<int> queue;
            dist[source] = 0.0;
            queue.push(source);
            in_queue[source] = true;

            while (!queue.empty()) {
                const int vertex = queue.front();
                queue.pop();
                in_queue[vertex] = false;

                for (int edge_index = 0; edge_index < static_cast<int>(graph_[vertex].size()); ++edge_index) {
                    const FlowEdge& edge = graph_[vertex][edge_index];

                    if (edge.capacity <= kFlowTolerance) {
                        continue;
                    }

                    if (dist[vertex] + edge.cost + kFlowTolerance < dist[edge.to]) {
                        dist[edge.to] = dist[vertex] + edge.cost;
                        parent_vertex[edge.to] = vertex;
                        parent_edge[edge.to] = edge_index;

                        if (!in_queue[edge.to]) {
                            queue.push(edge.to);
                            in_queue[edge.to] = true;
                        }
                    }
                }
            }

            if (!is_finite(dist[sink])) {
                throw std::logic_error("Min-cost flow could not route all mass.");
            }

            double augment = required_flow - sent;

            for (int vertex = sink; vertex != source; vertex = parent_vertex[vertex]) {
                if (vertex < 0) {
                    throw std::logic_error("Min-cost flow path reconstruction failed.");
                }

                const FlowEdge& edge = graph_[parent_vertex[vertex]][parent_edge[vertex]];
                augment = std::min(augment, edge.capacity);
            }

            if (augment <= kFlowTolerance) {
                throw std::logic_error("Min-cost flow produced zero augmentation.");
            }

            for (int vertex = sink; vertex != source; vertex = parent_vertex[vertex]) {
                FlowEdge& edge = graph_[parent_vertex[vertex]][parent_edge[vertex]];
                FlowEdge& reverse = graph_[vertex][edge.rev];

                edge.capacity -= augment;
                reverse.capacity += augment;
                total_cost += augment * edge.cost;
            }

            sent += augment;
        }

        return total_cost;
    }

private:
    std::vector<std::vector<FlowEdge>> graph_;
};

double transport_cost_between_nodes_naive(
    const TransportNode& source,
    const TransportNode& target
) {
    if (source.is_basepoint && target.is_basepoint) {
        return 0.0;
    }

    if (source.is_basepoint && !target.is_basepoint) {
        return atom2_diagonal_distance_naive(target.atom);
    }

    if (!source.is_basepoint && target.is_basepoint) {
        return atom2_diagonal_distance_naive(source.atom);
    }

    return atom2_strengthened_distance_naive(source.atom, target.atom);
}

double transport_cost_between_nodes_certified(
    const TransportNode& source,
    const TransportNode& target,
    WassersteinMemo& memo
) {
    if (source.is_basepoint && target.is_basepoint) {
        return 0.0;
    }

    if (source.is_basepoint && !target.is_basepoint) {
        return atom2_diagonal_distance_certified(target.atom, memo);
    }

    if (!source.is_basepoint && target.is_basepoint) {
        return atom2_diagonal_distance_certified(source.atom, memo);
    }

    return atom2_strengthened_distance_certified(source.atom, target.atom, memo);
}

double signed_transport_norm_to_zero_naive(const VPD2& diagram) {
    std::vector<TransportNode> supplies;
    std::vector<double> supply_mass;
    std::vector<TransportNode> demands;
    std::vector<double> demand_mass;

    double total_coefficient = 0.0;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (!is_finite(coefficient)) {
            throw std::invalid_argument("Virtual diagram coefficient must be finite.");
        }

        total_coefficient += coefficient;

        const double positive = positive_part(coefficient);
        const double negative = negative_part(coefficient);

        if (positive > 0.0) {
            supplies.push_back(TransportNode::from_atom(atom));
            supply_mass.push_back(positive);
        }

        if (negative > 0.0) {
            demands.push_back(TransportNode::from_atom(atom));
            demand_mass.push_back(negative);
        }
    }

    const double basepoint_coefficient = -total_coefficient;

    if (basepoint_coefficient > coefficient_tolerance()) {
        supplies.push_back(TransportNode::basepoint());
        supply_mass.push_back(basepoint_coefficient);
    } else if (basepoint_coefficient < -coefficient_tolerance()) {
        demands.push_back(TransportNode::basepoint());
        demand_mass.push_back(-basepoint_coefficient);
    }

    double total_supply = 0.0;
    for (double value : supply_mass) {
        total_supply += value;
    }

    double total_demand = 0.0;
    for (double value : demand_mass) {
        total_demand += value;
    }

    if (std::abs(total_supply - total_demand) > kBalanceTolerance) {
        throw std::logic_error("Signed transport problem is unbalanced.");
    }

    if (total_supply <= coefficient_tolerance()) {
        return 0.0;
    }

    const int source = 0;
    const int supply_offset = 1;
    const int demand_offset = supply_offset + static_cast<int>(supplies.size());
    const int sink = demand_offset + static_cast<int>(demands.size());
    const int vertex_count = sink + 1;

    MinCostFlow flow(vertex_count);

    for (int i = 0; i < static_cast<int>(supplies.size()); ++i) {
        flow.add_edge(source, supply_offset + i, supply_mass[i], 0.0);
    }

    for (int j = 0; j < static_cast<int>(demands.size()); ++j) {
        flow.add_edge(demand_offset + j, sink, demand_mass[j], 0.0);
    }

    for (int i = 0; i < static_cast<int>(supplies.size()); ++i) {
        for (int j = 0; j < static_cast<int>(demands.size()); ++j) {
            const double cost = transport_cost_between_nodes_naive(supplies[i], demands[j]);
            flow.add_edge(supply_offset + i, demand_offset + j, total_supply, cost);
        }
    }

    return flow.min_cost(source, sink, total_supply);
}

double signed_transport_norm_to_zero_certified(
    const VPD2& diagram,
    WassersteinMemo& memo
) {
    std::vector<TransportNode> supplies;
    std::vector<double> supply_mass;
    std::vector<TransportNode> demands;
    std::vector<double> demand_mass;

    double total_coefficient = 0.0;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (!is_finite(coefficient)) {
            throw std::invalid_argument("Virtual diagram coefficient must be finite.");
        }

        total_coefficient += coefficient;

        const double positive = positive_part(coefficient);
        const double negative = negative_part(coefficient);

        if (positive > 0.0) {
            supplies.push_back(TransportNode::from_atom(atom));
            supply_mass.push_back(positive);
        }

        if (negative > 0.0) {
            demands.push_back(TransportNode::from_atom(atom));
            demand_mass.push_back(negative);
        }
    }

    const double basepoint_coefficient = -total_coefficient;

    if (basepoint_coefficient > coefficient_tolerance()) {
        supplies.push_back(TransportNode::basepoint());
        supply_mass.push_back(basepoint_coefficient);
    } else if (basepoint_coefficient < -coefficient_tolerance()) {
        demands.push_back(TransportNode::basepoint());
        demand_mass.push_back(-basepoint_coefficient);
    }

    double total_supply = 0.0;
    for (double value : supply_mass) {
        total_supply += value;
    }

    double total_demand = 0.0;
    for (double value : demand_mass) {
        total_demand += value;
    }

    if (std::abs(total_supply - total_demand) > kBalanceTolerance) {
        throw std::logic_error("Signed transport problem is unbalanced.");
    }

    if (total_supply <= coefficient_tolerance()) {
        return 0.0;
    }

    const int source = 0;
    const int supply_offset = 1;
    const int demand_offset = supply_offset + static_cast<int>(supplies.size());
    const int sink = demand_offset + static_cast<int>(demands.size());
    const int vertex_count = sink + 1;

    MinCostFlow flow(vertex_count);

    for (int i = 0; i < static_cast<int>(supplies.size()); ++i) {
        flow.add_edge(source, supply_offset + i, supply_mass[i], 0.0);
    }

    for (int j = 0; j < static_cast<int>(demands.size()); ++j) {
        flow.add_edge(demand_offset + j, sink, demand_mass[j], 0.0);
    }

    for (int i = 0; i < static_cast<int>(supplies.size()); ++i) {
        for (int j = 0; j < static_cast<int>(demands.size()); ++j) {
            const double cost = transport_cost_between_nodes_certified(supplies[i], demands[j], memo);
            flow.add_edge(supply_offset + i, demand_offset + j, total_supply, cost);
        }
    }

    return flow.min_cost(source, sink, total_supply);
}

}  // namespace

Atom2PairKey::Atom2PairKey(const Atom2& first_value, const Atom2& second_value)
    : first(first_value), second(second_value) {}

bool Atom2PairKey::operator<(const Atom2PairKey& other) const {
    return std::tie(first, second) < std::tie(other.first, other.second);
}

void WassersteinMemo::clear() {
    atom1_empty_cost.clear();
    atom2_diagonal_cost.clear();
    atom2_pair_cost.clear();
}

double base_distance(double x, double y) {
    if (!is_finite(x) || !is_finite(y)) {
        throw std::invalid_argument("Base metric arguments must be finite.");
    }

    return std::abs(x - y);
}

double atom1_product_distance(const Atom1& first, const Atom1& second) {
    validate_atom(first);
    validate_atom(second);

    return base_distance(first.birth, second.birth) +
           base_distance(first.death, second.death);
}

double atom1_diagonal_distance(const Atom1& atom) {
    validate_atom(atom);

    return atom.death - atom.birth;
}

double atom1_strengthened_distance(const Atom1& first, const Atom1& second) {
    validate_atom(first);
    validate_atom(second);

    const double product = atom1_product_distance(first, second);
    const double through_diagonal =
        atom1_diagonal_distance(first) + atom1_diagonal_distance(second);

    return std::min(product, through_diagonal);
}

double atom1_empty_cost(const Atom1& atom) {
    return atom1_diagonal_distance(atom);
}

double atom1_empty_cost_certified(const Atom1& atom, WassersteinMemo& memo) {
    auto it = memo.atom1_empty_cost.find(atom);
    if (it != memo.atom1_empty_cost.end()) {
        return it->second;
    }

    const double value = atom1_empty_cost(atom);
    memo.atom1_empty_cost[atom] = value;
    return value;
}

double atom2_product_distance_naive(const Atom2& first, const Atom2& second) {
    validate_atom(first);
    validate_atom(second);

    return atom1_strengthened_distance(first.left, second.left) +
           atom1_strengthened_distance(first.right, second.right);
}

double atom2_diagonal_distance_naive(const Atom2& atom) {
    validate_atom(atom);

    return atom1_strengthened_distance(atom.left, atom.right);
}

double atom2_strengthened_distance_naive(const Atom2& first, const Atom2& second) {
    validate_atom(first);
    validate_atom(second);

    const double product = atom2_product_distance_naive(first, second);
    const double through_diagonal =
        atom2_diagonal_distance_naive(first) + atom2_diagonal_distance_naive(second);

    return std::min(product, through_diagonal);
}

double atom2_product_distance_certified(
    const Atom2& first,
    const Atom2& second,
    WassersteinMemo& memo
) {
    validate_atom(first);
    validate_atom(second);

    return atom1_strengthened_distance(first.left, second.left) +
           atom1_strengthened_distance(first.right, second.right);
}

double atom2_diagonal_distance_certified(
    const Atom2& atom,
    WassersteinMemo& memo
) {
    auto it = memo.atom2_diagonal_cost.find(atom);
    if (it != memo.atom2_diagonal_cost.end()) {
        return it->second;
    }

    const double value = atom2_diagonal_distance_naive(atom);
    memo.atom2_diagonal_cost[atom] = value;
    return value;
}

double atom2_strengthened_distance_certified(
    const Atom2& first,
    const Atom2& second,
    WassersteinMemo& memo
) {
    validate_atom(first);
    validate_atom(second);

    const Atom2PairKey key = symmetric_atom2_key(first, second);

    auto it = memo.atom2_pair_cost.find(key);
    if (it != memo.atom2_pair_cost.end()) {
        return it->second;
    }

    const double first_diagonal = atom2_diagonal_distance_certified(first, memo);
    const double second_diagonal = atom2_diagonal_distance_certified(second, memo);
    const double diagonal_path = first_diagonal + second_diagonal;

    const double lower_bound =
        std::abs(atom1_empty_cost_certified(first.left, memo) -
                 atom1_empty_cost_certified(second.left, memo)) +
        std::abs(atom1_empty_cost_certified(first.right, memo) -
                 atom1_empty_cost_certified(second.right, memo));

    if (lower_bound >= diagonal_path) {
        memo.atom2_pair_cost[key] = diagonal_path;
        return diagonal_path;
    }

    const double product = atom2_product_distance_certified(first, second, memo);
    const double value = std::min(product, diagonal_path);

    memo.atom2_pair_cost[key] = value;
    return value;
}

double W1_PD1(const PD1& first, const PD1& second) {
    const std::vector<Atom1> left_atoms = expanded_atom1_support(first);
    const std::vector<Atom1> right_atoms = expanded_atom1_support(second);

    return assign_from_atom1_costs(left_atoms, right_atoms);
}

double W1_PD2_naive(const PD2& first, const PD2& second) {
    const std::vector<Atom2> left_atoms = expanded_atom2_support(first);
    const std::vector<Atom2> right_atoms = expanded_atom2_support(second);

    return assign_from_atom2_costs_naive(left_atoms, right_atoms);
}

double W1_PD2_certified(
    const PD2& first,
    const PD2& second,
    WassersteinMemo& memo
) {
    const std::vector<Atom2> left_atoms = expanded_atom2_support(first);
    const std::vector<Atom2> right_atoms = expanded_atom2_support(second);

    return assign_from_atom2_costs_certified(left_atoms, right_atoms, memo);
}

double W1_VPD2_to_zero_naive(const VPD2& diagram) {
    return signed_transport_norm_to_zero_naive(diagram);
}

double W1_VPD2_to_zero_certified(const VPD2& diagram) {
    WassersteinMemo memo;
    return W1_VPD2_to_zero_certified(diagram, memo);
}

double W1_VPD2_to_zero_certified(
    const VPD2& diagram,
    WassersteinMemo& memo
) {
    return signed_transport_norm_to_zero_certified(diagram, memo);
}

}  // namespace vpd