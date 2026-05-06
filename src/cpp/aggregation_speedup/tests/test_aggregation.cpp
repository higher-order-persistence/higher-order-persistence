#include "../utils/aggregation.hpp"

#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>

using namespace vpd;

namespace {

bool close(double first, double second) {
    return std::abs(first - second) < 1.0e-12;
}

bool close_complex(std::complex<double> first, std::complex<double> second) {
    return std::abs(first - second) < 1.0e-10;
}

}  // namespace

int main() {
    const Atom1 outer(0.1, 0.9);
    const Atom1 middle(0.2, 0.8);
    const Atom1 inner(0.3, 0.6);
    const Atom1 incomparable(0.2, 0.4);

    {
        assert(preorder_atom1(inner, outer));
        assert(preorder_atom1(middle, outer));
        assert(preorder_atom1(inner, middle));
        assert(!preorder_atom1(outer, inner));
        assert(!preorder_atom1(outer, middle));
    }

    {
        VPD1 diagram;
        add_to_diagram(diagram, inner, 2.0);
        add_to_diagram(diagram, outer, 1.0);

        VPD2 aggregate = B1(diagram, diagram);

        Atom2 expected(inner, outer);
        Atom2 invalid(outer, inner);
        Atom2 killed_inner(inner, inner);
        Atom2 killed_outer(outer, outer);

        assert(aggregate.find(expected) != aggregate.end());
        assert(close(aggregate.at(expected), 2.0));

        assert(aggregate.find(invalid) == aggregate.end());
        assert(aggregate.find(killed_inner) == aggregate.end());
        assert(aggregate.find(killed_outer) == aggregate.end());

        assert(support_size(aggregate) == 1);
    }

    {
        VPD1 first;
        VPD1 second;

        add_to_diagram(first, inner, 1.0);
        add_to_diagram(second, outer, 1.0);

        VPD2 result = B1(first, second);

        assert(support_size(result) == 1);
        assert(close(result.at(Atom2(inner, outer)), 1.0));
    }

    {
        VPD1 first;
        VPD1 second;

        add_to_diagram(first, outer, 1.0);
        add_to_diagram(second, inner, 1.0);

        VPD2 result = B1(first, second);

        assert(result.empty());
    }

    {
        VPD1 x;
        VPD1 y;
        VPD1 z;

        add_to_diagram(x, inner, 1.0);
        add_to_diagram(y, outer, 1.0);
        add_to_diagram(z, incomparable, 1.0);

        VPD1 x_plus_z = add_diagrams(x, z);

        VPD2 left = B1(x_plus_z, y);
        VPD2 right = add_diagrams(B1(x, y), B1(z, y));

        assert(left.size() == right.size());

        for (const auto& [atom, coefficient] : left) {
            assert(right.find(atom) != right.end());
            assert(close(right.at(atom), coefficient));
        }
    }

    {
        VPD1 x;
        VPD1 y;
        VPD1 z;

        add_to_diagram(x, inner, 1.0);
        add_to_diagram(y, outer, 1.0);
        add_to_diagram(z, middle, -2.0);

        VPD1 y_plus_z = add_diagrams(y, z);

        VPD2 left = B1(x, y_plus_z);
        VPD2 right = add_diagrams(B1(x, y), B1(x, z));

        assert(left.size() == right.size());

        for (const auto& [atom, coefficient] : left) {
            assert(right.find(atom) != right.end());
            assert(close(right.at(atom), coefficient));
        }
    }

    {
        VPD1 first;
        VPD1 second;

        add_to_diagram(first, inner, 1.0);
        add_to_diagram(first, outer, 1.0);

        add_to_diagram(second, inner, 2.0);
        add_to_diagram(second, outer, -1.0);

        std::vector<VPD1> diagrams{first, second};

        VPD2 sum = A1_sum_explicit(diagrams);
        VPD2 mean = mean_A1_explicit(diagrams);

        for (const auto& [atom, coefficient] : sum) {
            assert(mean.find(atom) != mean.end());
            assert(close(mean.at(atom), coefficient / 2.0));
        }
    }

    {
        VPD1 diagram;
        add_to_diagram(diagram, inner, 1.0);
        add_to_diagram(diagram, outer, 2.0);
        add_to_diagram(diagram, middle, -1.0);

        auto phase = [](const Atom1& atom) {
            return atom.birth + 2.0 * atom.death;
        };

        const auto pairwise = harmonic_B1_pairwise_reference(diagram, diagram, phase);
        const auto zeta = harmonic_B1_zeta(diagram, phase);
        const double exponent = coboundary_exponent_B1(diagram, phase);

        assert(close_complex(pairwise, zeta));
        assert(close_complex(zeta, character_from_exponent(exponent)));
    }

    {
        VPD1 first;
        VPD1 second;

        add_to_diagram(first, inner, 1.0);
        add_to_diagram(first, outer, 1.0);

        add_to_diagram(second, inner, -2.0);
        add_to_diagram(second, outer, 3.0);

        std::vector<VPD1> diagrams{first, second};

        auto phase = [](const Atom1& atom) {
            return 3.0 * atom.birth - atom.death;
        };

        const std::complex<double> sum_value = A1_sum_harmonic_zeta(diagrams, phase);
        const std::complex<double> mean_value = mean_A1_harmonic_zeta(diagrams, phase);

        const double exponent_sum =
            coboundary_exponent_B1(first, phase) +
            coboundary_exponent_B1(second, phase);
        const double exponent_mean = exponent_sum / 2.0;

        assert(close_complex(sum_value, character_from_exponent(exponent_sum)));
        assert(close_complex(mean_value, character_from_exponent(exponent_mean)));
    }

    std::cout << "test_aggregation passed\n";
    return 0;
}