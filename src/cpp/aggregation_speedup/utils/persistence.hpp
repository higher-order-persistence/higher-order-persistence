#ifndef VPD_PERSISTENCE_HPP
#define VPD_PERSISTENCE_HPP

#include "../data/graph.hpp"
#include "diagrams.hpp"

#include <vector>

namespace vpd {

struct Simplex {
    std::vector<int> vertices;
    double filtration{};
    int dimension{};

    bool operator<(const Simplex& other) const;
    bool operator==(const Simplex& other) const;
};

std::vector<Simplex> build_clique_filtration(const Graph& graph);

PD1 compute_H1_persistence(const Graph& graph);

}  // namespace vpd

#endif