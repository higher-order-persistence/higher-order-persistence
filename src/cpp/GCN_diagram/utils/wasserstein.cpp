#include "wasserstein.hpp"

#include "hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>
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

void require_same_level(int first_level, int second_level) {
    if (first_level != second_level) {
        throw std::invalid_argument("Recursive objects must have the same level.");
    }
}

void validate_recursive_diagram(const RecursiveDiagram& diagram);

void validate_recursive_atom(const RecursiveAtom& atom) {
    if (!atom.left || !atom.right) {
        throw std::invalid_argument("Recursive atom components must be non-null.");
    }

    if (atom.level <= 0) {
        throw std::invalid_argument("Recursive atom level must be positive.");
    }

    validate_recursive_diagram(*atom.left);
    validate_recursive_diagram(*atom.right);

    if (atom.left->level != atom.level - 1 || atom.right->level != atom.level - 1) {
        throw std::invalid_argument("Recursive atom component levels are inconsistent.");
    }
}

void validate_recursive_diagram(const RecursiveDiagram& diagram) {
    if (diagram.level < 0) {
        throw std::invalid_argument("Recursive diagram level must be nonnegative.");
    }

    for (const auto& [atom, coefficient] : diagram.atoms) {
        validate_recursive_atom(atom);

        if (atom.level != diagram.level) {
            throw std::invalid_argument("Recursive diagram contains an atom at the wrong level.");
        }

        if (!is_finite(coefficient)) {
            throw std::invalid_argument("Recursive diagram coefficient must be finite.");
        }
    }
}

Atom2PairKey symmetric_atom2_key(const Atom2& first, const Atom2& second) {
    if (second < first) {
        return Atom2PairKey(second, first);
    }

    return Atom2PairKey(first, second);
}

RecursiveAtomPairKey symmetric_recursive_atom_key(
    const RecursiveAtom& first,
    const RecursiveAtom& second
) {
    if (second < first) {
        return RecursiveAtomPairKey(second, first);
    }

    return RecursiveAtomPairKey(first, second);
}

RecursiveDiagramPairKey symmetric_recursive_diagram_key(
    const RecursiveDiagram& first,
    const RecursiveDiagram& second
) {
    if (second < first) {
        return RecursiveDiagramPairKey(second, first);
    }

    return RecursiveDiagramPairKey(first, second);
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

std::vector<RecursiveAtom> expanded_recursive_support(const RecursiveDiagram& diagram) {
    validate_recursive_diagram(diagram);

    std::vector<RecursiveAtom> atoms;

    for (const auto& [atom, coefficient] : diagram.atoms) {
        if (!is_nonnegative_coefficient(coefficient)) {
            throw std::invalid_argument("Recursive diagram coefficients must be nonnegative.");
        }

        const double rounded = std::round(coefficient);

        if (std::abs(coefficient - rounded) > coefficient_tolerance()) {
            throw std::invalid_argument("Recursive diagram coefficients must be integer multiplicities.");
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

double assign_from_recursive_costs_naive(
    const std::vector<RecursiveAtom>& left_atoms,
    const std::vector<RecursiveAtom>& right_atoms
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
        left_diag[i] = recursive_atom_diagonal_distance_naive(left_atoms[i]);
    }

    for (std::size_t j = 0; j < ell; ++j) {
        right_diag[j] = recursive_atom_diagonal_distance_naive(right_atoms[j]);
    }

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < ell; ++j) {
            off[i][j] = recursive_atom_strengthened_distance_naive(left_atoms[i], right_atoms[j]);
        }
    }

    const std::vector<std::vector<double>> cost =
        make_square_cost_matrix(off, left_diag, right_diag);

    HungarianSolver solver;
    return solver.solve_min_cost(cost);
}

double assign_from_recursive_costs_certified(
    const std::vector<RecursiveAtom>& left_atoms,
    const std::vector<RecursiveAtom>& right_atoms,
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
        left_diag[i] = recursive_atom_diagonal_distance_certified(left_atoms[i], memo);
    }

    for (std::size_t j = 0; j < ell; ++j) {
        right_diag[j] = recursive_atom_diagonal_distance_certified(right_atoms[j], memo);
    }

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < ell; ++j) {
            off[i][j] = recursive_atom_strengthened_distance_certified(
                left_atoms[i],
                right_atoms[j],
                memo
            );
        }
    }

    const std::vector<std::vector<double>> cost =
        make_square_cost_matrix(off, left_diag, right_diag);

    HungarianSolver solver;
    return solver.solve_min_cost(cost);
}

struct Atom2TransportNode {
    bool is_basepoint{};
    Atom2 atom{};

    static Atom2TransportNode basepoint() {
        Atom2TransportNode node;
        node.is_basepoint = true;
        return node;
    }

    static Atom2TransportNode from_atom(const Atom2& atom_value) {
        Atom2TransportNode node;
        node.is_basepoint = false;
        node.atom = atom_value;
        return node;
    }
};

struct RecursiveTransportNode {
    bool is_basepoint{};
    RecursiveAtom atom{};

    static RecursiveTransportNode basepoint() {
        RecursiveTransportNode node;
        node.is_basepoint = true;
        return node;
    }

    static RecursiveTransportNode from_atom(const RecursiveAtom& atom_value) {
        RecursiveTransportNode node;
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
        if (!is_finite(capacity) || capacity < -kFlowTolerance ||
            !is_finite(cost) || cost < -kFlowTolerance) {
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

double transport_cost_between_atom2_nodes_naive(
    const Atom2TransportNode& source,
    const Atom2TransportNode& target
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

double transport_cost_between_atom2_nodes_certified(
    const Atom2TransportNode& source,
    const Atom2TransportNode& target,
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

double transport_cost_between_recursive_nodes_naive(
    const RecursiveTransportNode& source,
    const RecursiveTransportNode& target
) {
    if (source.is_basepoint && target.is_basepoint) {
        return 0.0;
    }

    if (source.is_basepoint && !target.is_basepoint) {
        return recursive_atom_diagonal_distance_naive(target.atom);
    }

    if (!source.is_basepoint && target.is_basepoint) {
        return recursive_atom_diagonal_distance_naive(source.atom);
    }

    return recursive_atom_strengthened_distance_naive(source.atom, target.atom);
}

double transport_cost_between_recursive_nodes_certified(
    const RecursiveTransportNode& source,
    const RecursiveTransportNode& target,
    WassersteinMemo& memo
) {
    if (source.is_basepoint && target.is_basepoint) {
        return 0.0;
    }

    if (source.is_basepoint && !target.is_basepoint) {
        return recursive_atom_diagonal_distance_certified(target.atom, memo);
    }

    if (!source.is_basepoint && target.is_basepoint) {
        return recursive_atom_diagonal_distance_certified(source.atom, memo);
    }

    return recursive_atom_strengthened_distance_certified(source.atom, target.atom, memo);
}

template <class Node, class CostFunction>
double signed_transport_norm_to_zero_generic(
    const std::vector<std::pair<Node, double>>& signed_atoms,
    CostFunction cost_function
) {
    std::vector<Node> supplies;
    std::vector<double> supply_mass;
    std::vector<Node> demands;
    std::vector<double> demand_mass;

    double total_coefficient = 0.0;

    for (const auto& [node, coefficient] : signed_atoms) {
        if (!is_finite(coefficient)) {
            throw std::invalid_argument("Virtual diagram coefficient must be finite.");
        }

        total_coefficient += coefficient;

        const double positive = positive_part(coefficient);
        const double negative = negative_part(coefficient);

        if (positive > 0.0) {
            supplies.push_back(node);
            supply_mass.push_back(positive);
        }

        if (negative > 0.0) {
            demands.push_back(node);
            demand_mass.push_back(negative);
        }
    }

    const double basepoint_coefficient = -total_coefficient;

    if (basepoint_coefficient > coefficient_tolerance()) {
        supplies.push_back(Node::basepoint());
        supply_mass.push_back(basepoint_coefficient);
    } else if (basepoint_coefficient < -coefficient_tolerance()) {
        demands.push_back(Node::basepoint());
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
            flow.add_edge(
                supply_offset + i,
                demand_offset + j,
                total_supply,
                cost_function(supplies[i], demands[j])
            );
        }
    }

    return flow.min_cost(source, sink, total_supply);
}

double signed_transport_norm_to_zero_naive(const VPD2& diagram) {
    std::vector<std::pair<Atom2TransportNode, double>> signed_atoms;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);
        signed_atoms.push_back({Atom2TransportNode::from_atom(atom), coefficient});
    }

    return signed_transport_norm_to_zero_generic<Atom2TransportNode>(
        signed_atoms,
        [](const Atom2TransportNode& source, const Atom2TransportNode& target) {
            return transport_cost_between_atom2_nodes_naive(source, target);
        }
    );
}

double signed_transport_norm_to_zero_certified(
    const VPD2& diagram,
    WassersteinMemo& memo
) {
    std::vector<std::pair<Atom2TransportNode, double>> signed_atoms;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);
        signed_atoms.push_back({Atom2TransportNode::from_atom(atom), coefficient});
    }

    return signed_transport_norm_to_zero_generic<Atom2TransportNode>(
        signed_atoms,
        [&memo](const Atom2TransportNode& source, const Atom2TransportNode& target) {
            return transport_cost_between_atom2_nodes_certified(source, target, memo);
        }
    );
}

double signed_recursive_transport_norm_to_zero_naive(const RecursiveDiagram& diagram) {
    validate_recursive_diagram(diagram);

    std::vector<std::pair<RecursiveTransportNode, double>> signed_atoms;

    for (const auto& [atom, coefficient] : diagram.atoms) {
        signed_atoms.push_back({RecursiveTransportNode::from_atom(atom), coefficient});
    }

    return signed_transport_norm_to_zero_generic<RecursiveTransportNode>(
        signed_atoms,
        [](const RecursiveTransportNode& source, const RecursiveTransportNode& target) {
            return transport_cost_between_recursive_nodes_naive(source, target);
        }
    );
}

double signed_recursive_transport_norm_to_zero_certified(
    const RecursiveDiagram& diagram,
    WassersteinMemo& memo
) {
    validate_recursive_diagram(diagram);

    std::vector<std::pair<RecursiveTransportNode, double>> signed_atoms;

    for (const auto& [atom, coefficient] : diagram.atoms) {
        signed_atoms.push_back({RecursiveTransportNode::from_atom(atom), coefficient});
    }

    return signed_transport_norm_to_zero_generic<RecursiveTransportNode>(
        signed_atoms,
        [&memo](const RecursiveTransportNode& source, const RecursiveTransportNode& target) {
            return transport_cost_between_recursive_nodes_certified(source, target, memo);
        }
    );
}

bool preorder_recursive_diagram(
    const RecursiveDiagram& first,
    const RecursiveDiagram& second
) {
    validate_recursive_diagram(first);
    validate_recursive_diagram(second);
    require_same_level(first.level, second.level);

    if (first.atoms.empty()) {
        return true;
    }

    if (first.atoms.size() != second.atoms.size()) {
        return false;
    }

    for (const auto& [atom, coefficient] : first.atoms) {
        auto it = second.atoms.find(atom);

        if (it == second.atoms.end()) {
            return false;
        }

        if (std::abs(coefficient - it->second) > coefficient_tolerance()) {
            return false;
        }
    }

    return true;
}

bool equivalent_recursive_diagram(
    const RecursiveDiagram& first,
    const RecursiveDiagram& second
) {
    return preorder_recursive_diagram(first, second) &&
           preorder_recursive_diagram(second, first);
}

bool is_zero_recursive_atom(const RecursiveAtom& atom) {
    validate_recursive_atom(atom);
    return equivalent_recursive_diagram(*atom.left, *atom.right);
}

void add_to_recursive_diagram(
    RecursiveDiagram& diagram,
    const RecursiveAtom& atom,
    double coefficient
) {
    validate_recursive_atom(atom);

    if (diagram.level == 0) {
        diagram.level = atom.level;
    }

    if (diagram.level != atom.level) {
        throw std::invalid_argument("Cannot add recursive atom to diagram at different level.");
    }

    if (!is_finite(coefficient)) {
        throw std::invalid_argument("Recursive diagram coefficient must be finite.");
    }

    if (std::abs(coefficient) <= coefficient_tolerance()) {
        return;
    }

    if (is_zero_recursive_atom(atom)) {
        return;
    }

    diagram.atoms[atom] += coefficient;

    if (std::abs(diagram.atoms[atom]) <= coefficient_tolerance()) {
        diagram.atoms.erase(atom);
    }
}

}  // namespace

RecursiveAtom::RecursiveAtom(
    std::shared_ptr<RecursiveDiagram> left_value,
    std::shared_ptr<RecursiveDiagram> right_value
) : left(std::move(left_value)), right(std::move(right_value)) {
    if (!left || !right) {
        throw std::invalid_argument("Recursive atom components must be non-null.");
    }

    require_same_level(left->level, right->level);
    level = left->level + 1;
    validate_recursive_atom(*this);
}

bool RecursiveAtom::operator<(const RecursiveAtom& other) const {
    if (level != other.level) {
        return level < other.level;
    }

    if (!left || !right || !other.left || !other.right) {
        return std::tie(left, right) < std::tie(other.left, other.right);
    }

    if (*left < *other.left) {
        return true;
    }

    if (*other.left < *left) {
        return false;
    }

    return *right < *other.right;
}

bool RecursiveAtom::operator==(const RecursiveAtom& other) const {
    if (level != other.level) {
        return false;
    }

    if (!left || !right || !other.left || !other.right) {
        return left == other.left && right == other.right;
    }

    return *left == *other.left && *right == *other.right;
}

RecursiveDiagram::RecursiveDiagram(int level_value) : level(level_value) {
    if (level < 0) {
        throw std::invalid_argument("Recursive diagram level must be nonnegative.");
    }
}

bool RecursiveDiagram::operator<(const RecursiveDiagram& other) const {
    return std::tie(level, atoms) < std::tie(other.level, other.atoms);
}

bool RecursiveDiagram::operator==(const RecursiveDiagram& other) const {
    return level == other.level && atoms == other.atoms;
}

RecursiveAtomPairKey::RecursiveAtomPairKey(
    const RecursiveAtom& first_value,
    const RecursiveAtom& second_value
) : first(first_value), second(second_value) {}

bool RecursiveAtomPairKey::operator<(const RecursiveAtomPairKey& other) const {
    return std::tie(first, second) < std::tie(other.first, other.second);
}

RecursiveDiagramPairKey::RecursiveDiagramPairKey(
    const RecursiveDiagram& first_value,
    const RecursiveDiagram& second_value
) : first(first_value), second(second_value) {}

bool RecursiveDiagramPairKey::operator<(const RecursiveDiagramPairKey& other) const {
    return std::tie(first, second) < std::tie(other.first, other.second);
}

Atom2PairKey::Atom2PairKey(const Atom2& first_value, const Atom2& second_value)
    : first(first_value), second(second_value) {}

bool Atom2PairKey::operator<(const Atom2PairKey& other) const {
    return std::tie(first, second) < std::tie(other.first, other.second);
}

void WassersteinMemo::clear() {
    atom1_empty_cost.clear();
    atom2_diagonal_cost.clear();
    atom2_pair_cost.clear();
    recursive_empty_cost.clear();
    recursive_diagonal_cost.clear();
    recursive_atom_cost.clear();
    recursive_diagram_cost.clear();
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
    (void)memo;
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

double recursive_empty_cost_naive(const RecursiveDiagram& diagram) {
    validate_recursive_diagram(diagram);

    double total = 0.0;

    for (const auto& [atom, coefficient] : diagram.atoms) {
        if (coefficient > coefficient_tolerance()) {
            total += coefficient * recursive_atom_diagonal_distance_naive(atom);
        } else if (coefficient < -coefficient_tolerance()) {
            total += -coefficient * recursive_atom_diagonal_distance_naive(atom);
        }
    }

    return total;
}

double recursive_empty_cost_certified(const RecursiveDiagram& diagram, WassersteinMemo& memo) {
    validate_recursive_diagram(diagram);

    auto it = memo.recursive_empty_cost.find(diagram);
    if (it != memo.recursive_empty_cost.end()) {
        return it->second;
    }

    double total = 0.0;

    for (const auto& [atom, coefficient] : diagram.atoms) {
        if (coefficient > coefficient_tolerance()) {
            total += coefficient * recursive_atom_diagonal_distance_certified(atom, memo);
        } else if (coefficient < -coefficient_tolerance()) {
            total += -coefficient * recursive_atom_diagonal_distance_certified(atom, memo);
        }
    }

    memo.recursive_empty_cost[diagram] = total;
    return total;
}

double recursive_atom_diagonal_distance_naive(const RecursiveAtom& atom) {
    validate_recursive_atom(atom);
    return recursive_diagram_distance_naive(*atom.left, *atom.right);
}

double recursive_atom_diagonal_distance_certified(
    const RecursiveAtom& atom,
    WassersteinMemo& memo
) {
    validate_recursive_atom(atom);

    auto it = memo.recursive_diagonal_cost.find(atom);
    if (it != memo.recursive_diagonal_cost.end()) {
        return it->second;
    }

    const double value = recursive_diagram_distance_certified(*atom.left, *atom.right, memo);
    memo.recursive_diagonal_cost[atom] = value;
    return value;
}

double recursive_atom_strengthened_distance_naive(
    const RecursiveAtom& first,
    const RecursiveAtom& second
) {
    validate_recursive_atom(first);
    validate_recursive_atom(second);
    require_same_level(first.level, second.level);

    const double product =
        recursive_diagram_distance_naive(*first.left, *second.left) +
        recursive_diagram_distance_naive(*first.right, *second.right);

    const double through_diagonal =
        recursive_atom_diagonal_distance_naive(first) +
        recursive_atom_diagonal_distance_naive(second);

    return std::min(product, through_diagonal);
}

double recursive_atom_strengthened_distance_certified(
    const RecursiveAtom& first,
    const RecursiveAtom& second,
    WassersteinMemo& memo
) {
    validate_recursive_atom(first);
    validate_recursive_atom(second);
    require_same_level(first.level, second.level);

    const RecursiveAtomPairKey key = symmetric_recursive_atom_key(first, second);

    auto it = memo.recursive_atom_cost.find(key);
    if (it != memo.recursive_atom_cost.end()) {
        return it->second;
    }

    const double first_diagonal = recursive_atom_diagonal_distance_certified(first, memo);
    const double second_diagonal = recursive_atom_diagonal_distance_certified(second, memo);
    const double diagonal_path = first_diagonal + second_diagonal;

    const double lower_bound =
        std::abs(recursive_empty_cost_certified(*first.left, memo) -
                 recursive_empty_cost_certified(*second.left, memo)) +
        std::abs(recursive_empty_cost_certified(*first.right, memo) -
                 recursive_empty_cost_certified(*second.right, memo));

    if (lower_bound >= diagonal_path) {
        memo.recursive_atom_cost[key] = diagonal_path;
        return diagonal_path;
    }

    const double product =
        recursive_diagram_distance_certified(*first.left, *second.left, memo) +
        recursive_diagram_distance_certified(*first.right, *second.right, memo);

    const double value = std::min(product, diagonal_path);
    memo.recursive_atom_cost[key] = value;
    return value;
}

double recursive_diagram_distance_naive(
    const RecursiveDiagram& first,
    const RecursiveDiagram& second
) {
    validate_recursive_diagram(first);
    validate_recursive_diagram(second);
    require_same_level(first.level, second.level);

    const std::vector<RecursiveAtom> left_atoms = expanded_recursive_support(first);
    const std::vector<RecursiveAtom> right_atoms = expanded_recursive_support(second);

    return assign_from_recursive_costs_naive(left_atoms, right_atoms);
}

double recursive_diagram_distance_certified(
    const RecursiveDiagram& first,
    const RecursiveDiagram& second,
    WassersteinMemo& memo
) {
    validate_recursive_diagram(first);
    validate_recursive_diagram(second);
    require_same_level(first.level, second.level);

    const RecursiveDiagramPairKey key = symmetric_recursive_diagram_key(first, second);

    auto it = memo.recursive_diagram_cost.find(key);
    if (it != memo.recursive_diagram_cost.end()) {
        return it->second;
    }

    const std::vector<RecursiveAtom> left_atoms = expanded_recursive_support(first);
    const std::vector<RecursiveAtom> right_atoms = expanded_recursive_support(second);

    const double value = assign_from_recursive_costs_certified(left_atoms, right_atoms, memo);
    memo.recursive_diagram_cost[key] = value;
    return value;
}

RecursiveDiagram recursive_diagram_from_pd1(const PD1& diagram) {
    RecursiveDiagram result(1);

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (!is_finite(coefficient)) {
            throw std::invalid_argument("PD1 coefficient must be finite.");
        }

        PD1 left_pd;
        PD1 right_pd;

        add_to_diagram(left_pd, Atom1(atom.birth, atom.birth), 1.0);
        add_to_diagram(right_pd, Atom1(atom.death, atom.death), 1.0);

        RecursiveDiagram left_diagram(0);
        RecursiveDiagram right_diagram(0);

        auto left_ptr = std::make_shared<RecursiveDiagram>(left_diagram);
        auto right_ptr = std::make_shared<RecursiveDiagram>(right_diagram);

        RecursiveAtom recursive_atom(left_ptr, right_ptr);

        if (!is_zero_class(atom)) {
            result.atoms[recursive_atom] += coefficient;
        }
    }

    validate_recursive_diagram(result);
    return result;
}

RecursiveDiagram aggregate_recursive_once(const RecursiveDiagram& diagram) {
    validate_recursive_diagram(diagram);

    RecursiveDiagram result(diagram.level + 1);

    auto shared = std::make_shared<RecursiveDiagram>(diagram);

    for (const auto& [left_atom, left_coefficient] : diagram.atoms) {
        for (const auto& [right_atom, right_coefficient] : diagram.atoms) {
            if (right_atom < left_atom) {
                continue;
            }

            RecursiveDiagram left_singleton(diagram.level);
            RecursiveDiagram right_singleton(diagram.level);

            left_singleton.atoms[left_atom] = 1.0;
            right_singleton.atoms[right_atom] = 1.0;

            auto left_ptr = std::make_shared<RecursiveDiagram>(left_singleton);
            auto right_ptr = std::make_shared<RecursiveDiagram>(right_singleton);

            RecursiveAtom atom(left_ptr, right_ptr);

            add_to_recursive_diagram(result, atom, left_coefficient * right_coefficient);
        }
    }

    validate_recursive_diagram(result);
    (void)shared;
    return result;
}

RecursiveDiagram iterate_recursive_aggregation(
    const RecursiveDiagram& diagram,
    int additional_levels
) {
    if (additional_levels < 0) {
        throw std::invalid_argument("Number of additional levels must be nonnegative.");
    }

    RecursiveDiagram current = diagram;

    for (int level = 0; level < additional_levels; ++level) {
        current = aggregate_recursive_once(current);
    }

    return current;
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

double W1_recursive_to_zero_naive(const RecursiveDiagram& diagram) {
    return signed_recursive_transport_norm_to_zero_naive(diagram);
}

double W1_recursive_to_zero_certified(const RecursiveDiagram& diagram) {
    WassersteinMemo memo;
    return W1_recursive_to_zero_certified(diagram, memo);
}

double W1_recursive_to_zero_certified(
    const RecursiveDiagram& diagram,
    WassersteinMemo& memo
) {
    return signed_recursive_transport_norm_to_zero_certified(diagram, memo);
}

}  // namespace vpd