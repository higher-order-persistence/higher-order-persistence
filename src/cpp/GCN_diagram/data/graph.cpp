#include "graph.hpp"

#include <algorithm>
#include <cassert>
#include <stdexcept>

namespace vpd {

Graph::Graph(int vertex_count) : vertex_count_(vertex_count) {
    if (vertex_count < 0) {
        throw std::invalid_argument("Graph vertex count must be nonnegative.");
    }
}

int Graph::num_vertices() const {
    return vertex_count_;
}

int Graph::num_edges() const {
    return static_cast<int>(edges_.size());
}

void Graph::validate_vertex(int vertex) const {
    if (vertex < 0 || vertex >= vertex_count_) {
        throw std::invalid_argument("Graph vertex index is outside the vertex set.");
    }
}

std::pair<int, int> Graph::canonical_edge(int u, int v) const {
    validate_vertex(u);
    validate_vertex(v);

    if (u == v) {
        throw std::invalid_argument("Self-loops are not allowed.");
    }

    if (u > v) {
        std::swap(u, v);
    }

    return {u, v};
}

bool Graph::has_edge(int u, int v) const {
    const auto edge = canonical_edge(u, v);
    return edge_set_.find(edge) != edge_set_.end();
}

void Graph::add_edge(int u, int v, int step, double time) {
    const auto edge = canonical_edge(u, v);

    if (edge_set_.find(edge) != edge_set_.end()) {
        throw std::invalid_argument("Duplicate edge is not allowed.");
    }

    if (step < 0) {
        throw std::invalid_argument("Edge insertion step must be nonnegative.");
    }

    edge_set_.insert(edge);
    edges_.push_back(Edge{edge.first, edge.second, step, time});

    assert(edges_.size() == edge_set_.size());
}

const std::vector<Edge>& Graph::get_edges() const {
    return edges_;
}

std::vector<Edge>& Graph::mutable_edges() {
    return edges_;
}

}  // namespace vpd