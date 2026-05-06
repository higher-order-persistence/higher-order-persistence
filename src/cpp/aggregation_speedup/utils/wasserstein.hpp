#ifndef VPD_WASSERSTEIN_HPP
#define VPD_WASSERSTEIN_HPP

#include "diagrams.hpp"

#include <map>

namespace vpd {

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

}  // namespace vpd

#endif