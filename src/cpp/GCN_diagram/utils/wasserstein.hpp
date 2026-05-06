#ifndef VPD_WASSERSTEIN_HPP
#define VPD_WASSERSTEIN_HPP

#include "diagrams.hpp"

#include <map>
#include <memory>
#include <vector>

namespace vpd {

struct RecursiveDiagram;

struct RecursiveAtom {
    std::shared_ptr<RecursiveDiagram> left;
    std::shared_ptr<RecursiveDiagram> right;
    int level{};

    RecursiveAtom() = default;
    RecursiveAtom(
        std::shared_ptr<RecursiveDiagram> left_value,
        std::shared_ptr<RecursiveDiagram> right_value
    );

    bool operator<(const RecursiveAtom& other) const;
    bool operator==(const RecursiveAtom& other) const;
};

struct RecursiveDiagram {
    int level{};
    std::map<RecursiveAtom, double> atoms;

    RecursiveDiagram() = default;
    explicit RecursiveDiagram(int level_value);

    bool operator<(const RecursiveDiagram& other) const;
    bool operator==(const RecursiveDiagram& other) const;
};

struct RecursiveAtomPairKey {
    RecursiveAtom first;
    RecursiveAtom second;

    RecursiveAtomPairKey() = default;
    RecursiveAtomPairKey(const RecursiveAtom& first_value, const RecursiveAtom& second_value);

    bool operator<(const RecursiveAtomPairKey& other) const;
};

struct RecursiveDiagramPairKey {
    RecursiveDiagram first;
    RecursiveDiagram second;

    RecursiveDiagramPairKey() = default;
    RecursiveDiagramPairKey(
        const RecursiveDiagram& first_value,
        const RecursiveDiagram& second_value
    );

    bool operator<(const RecursiveDiagramPairKey& other) const;
};

struct Atom2PairKey {
    Atom2 first;
    Atom2 second;

    Atom2PairKey() = default;
    Atom2PairKey(const Atom2& first_value, const Atom2& second_value);

    bool operator<(const Atom2PairKey& other) const;
};

class WassersteinMemo {
public:
    std::map<Atom1, double> atom1_empty_cost;
    std::map<Atom2, double> atom2_diagonal_cost;
    std::map<Atom2PairKey, double> atom2_pair_cost;

    std::map<RecursiveDiagram, double> recursive_empty_cost;
    std::map<RecursiveAtom, double> recursive_diagonal_cost;
    std::map<RecursiveAtomPairKey, double> recursive_atom_cost;
    std::map<RecursiveDiagramPairKey, double> recursive_diagram_cost;

    void clear();
};

double base_distance(double x, double y);

double atom1_product_distance(const Atom1& first, const Atom1& second);
double atom1_diagonal_distance(const Atom1& atom);
double atom1_strengthened_distance(const Atom1& first, const Atom1& second);
double atom1_empty_cost(const Atom1& atom);
double atom1_empty_cost_certified(const Atom1& atom, WassersteinMemo& memo);

double atom2_product_distance_naive(const Atom2& first, const Atom2& second);
double atom2_diagonal_distance_naive(const Atom2& atom);
double atom2_strengthened_distance_naive(const Atom2& first, const Atom2& second);

double atom2_product_distance_certified(
    const Atom2& first,
    const Atom2& second,
    WassersteinMemo& memo
);

double atom2_diagonal_distance_certified(
    const Atom2& atom,
    WassersteinMemo& memo
);

double atom2_strengthened_distance_certified(
    const Atom2& first,
    const Atom2& second,
    WassersteinMemo& memo
);

double recursive_empty_cost_naive(const RecursiveDiagram& diagram);
double recursive_empty_cost_certified(const RecursiveDiagram& diagram, WassersteinMemo& memo);

double recursive_atom_diagonal_distance_naive(const RecursiveAtom& atom);
double recursive_atom_diagonal_distance_certified(
    const RecursiveAtom& atom,
    WassersteinMemo& memo
);

double recursive_atom_strengthened_distance_naive(
    const RecursiveAtom& first,
    const RecursiveAtom& second
);

double recursive_atom_strengthened_distance_certified(
    const RecursiveAtom& first,
    const RecursiveAtom& second,
    WassersteinMemo& memo
);

double recursive_diagram_distance_naive(
    const RecursiveDiagram& first,
    const RecursiveDiagram& second
);

double recursive_diagram_distance_certified(
    const RecursiveDiagram& first,
    const RecursiveDiagram& second,
    WassersteinMemo& memo
);

RecursiveDiagram recursive_diagram_from_pd1(const PD1& diagram);

RecursiveDiagram aggregate_recursive_once(const RecursiveDiagram& diagram);

RecursiveDiagram iterate_recursive_aggregation(
    const RecursiveDiagram& diagram,
    int additional_levels
);

double W1_PD1(const PD1& first, const PD1& second);

double W1_PD2_naive(const PD2& first, const PD2& second);

double W1_PD2_certified(
    const PD2& first,
    const PD2& second,
    WassersteinMemo& memo
);

double W1_VPD2_to_zero_naive(const VPD2& diagram);

double W1_VPD2_to_zero_certified(const VPD2& diagram);

double W1_VPD2_to_zero_certified(
    const VPD2& diagram,
    WassersteinMemo& memo
);

double W1_recursive_to_zero_naive(const RecursiveDiagram& diagram);

double W1_recursive_to_zero_certified(const RecursiveDiagram& diagram);

double W1_recursive_to_zero_certified(
    const RecursiveDiagram& diagram,
    WassersteinMemo& memo
);

}  // namespace vpd

#endif