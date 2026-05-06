#ifndef VPD_GRAPH_HPP
#define VPD_GRAPH_HPP

#include <set>
#include <utility>
#include <vector>

namespace vpd {

struct Edge {
    int u{};
    int v{};
    int step{};
    double time{};
};

class Graph {
public:
    explicit Graph(int vertex_count = 0);

    int num_vertices() const;
    int num_edges() const;

    bool has_edge(int u, int v) const;

    void add_edge(int u, int v, int step = 0, double time = 0.0);

    const std::vector<Edge>& get_edges() const;
    std::vector<Edge>& mutable_edges();

private:
    int vertex_count_{};
    std::vector<Edge> edges_;
    std::set<std::pair<int, int>> edge_set_;

    void validate_vertex(int vertex) const;
    std::pair<int, int> canonical_edge(int u, int v) const;
};

}  // namespace vpd

#endif