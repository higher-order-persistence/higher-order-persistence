#include "persistence.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace vpd {

namespace {

using SimplexKey = std::vector<int>;

SimplexKey make_vertex_key(int vertex) {
    return {vertex};
}

SimplexKey make_edge_key(int u, int v) {
    if (u == v) {
        throw std::invalid_argument("Self-loops are not allowed in the clique filtration.");
    }

    if (u > v) {
        std::swap(u, v);
    }

    return {u, v};
}

SimplexKey make_triangle_key(int u, int v, int w) {
    if (u == v || u == w || v == w) {
        throw std::invalid_argument("Triangle vertices must be distinct.");
    }

    std::vector<int> key{u, v, w};
    std::sort(key.begin(), key.end());
    return key;
}

void validate_filtration_value(double value) {
    if (!is_finite(value) || value < 0.0 || value > 1.0) {
        throw std::invalid_argument("Filtration values must lie in [0,1].");
    }
}

std::vector<SimplexKey> face_keys(const Simplex& simplex) {
    std::vector<SimplexKey> faces;

    if (simplex.dimension == 0) {
        return faces;
    }

    if (simplex.dimension == 1) {
        faces.push_back(make_vertex_key(simplex.vertices[0]));
        faces.push_back(make_vertex_key(simplex.vertices[1]));
        return faces;
    }

    if (simplex.dimension == 2) {
        const int a = simplex.vertices[0];
        const int b = simplex.vertices[1];
        const int c = simplex.vertices[2];

        faces.push_back(make_edge_key(a, b));
        faces.push_back(make_edge_key(a, c));
        faces.push_back(make_edge_key(b, c));
        return faces;
    }

    throw std::invalid_argument("This implementation supports simplices only up to dimension 2.");
}

void validate_simplex(const Simplex& simplex, int vertex_count) {
    validate_filtration_value(simplex.filtration);

    if (simplex.dimension < 0 || simplex.dimension > 2) {
        throw std::invalid_argument("Simplex dimension must be 0, 1, or 2.");
    }

    if (static_cast<int>(simplex.vertices.size()) != simplex.dimension + 1) {
        throw std::invalid_argument("Simplex has inconsistent dimension and vertex count.");
    }

    if (!std::is_sorted(simplex.vertices.begin(), simplex.vertices.end())) {
        throw std::invalid_argument("Simplex vertices must be sorted.");
    }

    for (int vertex : simplex.vertices) {
        if (vertex < 0 || vertex >= vertex_count) {
            throw std::invalid_argument("Simplex contains vertex outside graph vertex set.");
        }
    }

    for (std::size_t i = 1; i < simplex.vertices.size(); ++i) {
        if (simplex.vertices[i - 1] == simplex.vertices[i]) {
            throw std::invalid_argument("Simplex contains repeated vertices.");
        }
    }
}

void validate_filtration_order(const std::vector<Simplex>& filtration, int vertex_count) {
    std::map<SimplexKey, double> simplex_time;

    for (const Simplex& simplex : filtration) {
        validate_simplex(simplex, vertex_count);

        const SimplexKey key = simplex.vertices;

        if (simplex_time.find(key) != simplex_time.end()) {
            throw std::logic_error("Duplicate simplex in filtration.");
        }

        simplex_time[key] = simplex.filtration;
    }

    for (const Simplex& simplex : filtration) {
        for (const SimplexKey& face : face_keys(simplex)) {
            auto face_it = simplex_time.find(face);

            if (face_it == simplex_time.end()) {
                throw std::logic_error("Filtration contains simplex whose face is missing.");
            }

            if (face_it->second > simplex.filtration) {
                throw std::logic_error("Filtration violates face-before-coface filtration values.");
            }
        }
    }
}

std::vector<int> symmetric_difference_mod2(
    const std::vector<int>& first,
    const std::vector<int>& second
) {
    std::vector<int> result;
    result.reserve(first.size() + second.size());

    std::set_symmetric_difference(
        first.begin(),
        first.end(),
        second.begin(),
        second.end(),
        std::back_inserter(result)
    );

    return result;
}

int low_index(const std::vector<int>& column) {
    if (column.empty()) {
        return -1;
    }

    return column.back();
}

std::vector<int> boundary_indices(
    const Simplex& simplex,
    const std::map<SimplexKey, int>& simplex_to_index
) {
    std::vector<int> boundary;

    for (const SimplexKey& face : face_keys(simplex)) {
        auto it = simplex_to_index.find(face);

        if (it == simplex_to_index.end()) {
            throw std::logic_error("Boundary face is missing from filtration index.");
        }

        boundary.push_back(it->second);
    }

    std::sort(boundary.begin(), boundary.end());
    return boundary;
}

}  // namespace

bool Simplex::operator<(const Simplex& other) const {
    return std::tie(filtration, dimension, vertices) <
           std::tie(other.filtration, other.dimension, other.vertices);
}

bool Simplex::operator==(const Simplex& other) const {
    return filtration == other.filtration &&
           dimension == other.dimension &&
           vertices == other.vertices;
}

std::vector<Simplex> build_clique_filtration(const Graph& graph) {
    const int vertex_count = graph.num_vertices();

    if (vertex_count < 0) {
        throw std::invalid_argument("Graph must have nonnegative vertex count.");
    }

    std::vector<Simplex> filtration;
    filtration.reserve(static_cast<std::size_t>(vertex_count) + graph.get_edges().size());

    for (int vertex = 0; vertex < vertex_count; ++vertex) {
        filtration.push_back(Simplex{make_vertex_key(vertex), 0.0, 0});
    }

    std::map<SimplexKey, double> edge_time;

    for (const Edge& edge : graph.get_edges()) {
        if (edge.u == edge.v) {
            throw std::invalid_argument("Self-loops are not allowed in the clique filtration.");
        }

        if (edge.u < 0 || edge.u >= vertex_count || edge.v < 0 || edge.v >= vertex_count) {
            throw std::invalid_argument("Graph edge has endpoint outside vertex set.");
        }

        validate_filtration_value(edge.time);

        const SimplexKey key = make_edge_key(edge.u, edge.v);

        if (edge_time.find(key) != edge_time.end()) {
            throw std::invalid_argument("Duplicate edge detected in graph.");
        }

        edge_time[key] = edge.time;
    }

    for (const auto& [key, time] : edge_time) {
        filtration.push_back(Simplex{key, time, 1});
    }

    for (int a = 0; a < vertex_count; ++a) {
        for (int b = a + 1; b < vertex_count; ++b) {
            const SimplexKey ab = make_edge_key(a, b);
            auto it_ab = edge_time.find(ab);

            if (it_ab == edge_time.end()) {
                continue;
            }

            for (int c = b + 1; c < vertex_count; ++c) {
                const SimplexKey ac = make_edge_key(a, c);
                const SimplexKey bc = make_edge_key(b, c);

                auto it_ac = edge_time.find(ac);
                auto it_bc = edge_time.find(bc);

                if (it_ac == edge_time.end() || it_bc == edge_time.end()) {
                    continue;
                }

                const double triangle_time =
                    std::max({it_ab->second, it_ac->second, it_bc->second});

                filtration.push_back(
                    Simplex{make_triangle_key(a, b, c), triangle_time, 2}
                );
            }
        }
    }

    std::sort(filtration.begin(), filtration.end());
    validate_filtration_order(filtration, vertex_count);

    return filtration;
}

PD1 compute_H1_persistence(const Graph& graph) {
    const std::vector<Simplex> filtration = build_clique_filtration(graph);

    std::map<SimplexKey, int> simplex_to_index;

    for (int index = 0; index < static_cast<int>(filtration.size()); ++index) {
        simplex_to_index[filtration[index].vertices] = index;
    }

    std::vector<std::vector<int>> reduced_columns(filtration.size());
    std::map<int, int> low_to_column;
    std::set<int> h1_birth_indices;
    std::set<int> killed_h1_birth_indices;

    PD1 diagram;

    for (int column_index = 0; column_index < static_cast<int>(filtration.size()); ++column_index) {
        std::vector<int> column = boundary_indices(filtration[column_index], simplex_to_index);

        while (!column.empty()) {
            const int low = low_index(column);
            auto paired_column = low_to_column.find(low);

            if (paired_column == low_to_column.end()) {
                break;
            }

            column = symmetric_difference_mod2(column, reduced_columns[paired_column->second]);
        }

        reduced_columns[column_index] = column;

        if (column.empty()) {
            if (filtration[column_index].dimension == 1) {
                h1_birth_indices.insert(column_index);
            }

            continue;
        }

        const int low = low_index(column);
        low_to_column[low] = column_index;

        if (filtration[column_index].dimension == 2 &&
            filtration[low].dimension == 1 &&
            h1_birth_indices.find(low) != h1_birth_indices.end()) {
            const double birth = filtration[low].filtration;
            const double death = filtration[column_index].filtration;

            if (death < birth) {
                throw std::logic_error("Invalid H1 persistence pair with death before birth.");
            }

            add_to_diagram(diagram, Atom1(birth, death), 1.0);
            killed_h1_birth_indices.insert(low);
        }
    }

    for (int birth_index : h1_birth_indices) {
        if (killed_h1_birth_indices.find(birth_index) != killed_h1_birth_indices.end()) {
            continue;
        }

        const double birth = filtration[birth_index].filtration;
        const double death = 1.0;

        if (death < birth) {
            throw std::logic_error("Invalid essential H1 persistence pair after truncation.");
        }

        add_to_diagram(diagram, Atom1(birth, death), 1.0);
    }

    clean_diagram(diagram);
    return diagram;
}

}  // namespace vpd