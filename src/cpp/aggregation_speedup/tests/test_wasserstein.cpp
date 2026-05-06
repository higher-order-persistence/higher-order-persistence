#include "../utils/aggregation.hpp"
#include "../utils/wasserstein.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace vpd;

namespace {

bool close(double first, double second) {
    return std::abs(first - second) < 1.0e-9;
}

}  // namespace

int main() {
    const Atom1 outer(0.1, 0.9);
    const Atom1 middle(0.2, 0.8);
    const Atom1 inner(0.3, 0.6);
    const Atom1 short_interval(0.4, 0.5);
    const Atom1 shifted(0.2, 0.7);

    {
        assert(close(base_distance(0.2, 0.7), 0.5));

        assert(close(
            atom1_product_distance(outer, inner),
            std::abs(outer.birth - inner.birth) + std::abs(outer.death - inner.death)
        ));

        assert(close(atom1_diagonal_distance(outer), 0.8));
        assert(close(atom1_diagonal_distance(inner), 0.3));

        const double product = atom1_product_distance(outer, inner);
        const double diagonal_path =
            atom1_diagonal_distance(outer) + atom1_diagonal_distance(inner);

        assert(close(atom1_strengthened_distance(outer, inner), std::min(product, diagonal_path)));
    }

    {
        PD1 first;
        PD1 second;

        add_to_diagram(first, outer, 1.0);
        add_to_diagram(second, inner, 1.0);

        assert(close(W1_PD1(first, second), atom1_strengthened_distance(outer, inner)));
    }

    {
        PD1 first;
        PD1 second;

        add_to_diagram(first, outer, 1.0);

        assert(close(W1_PD1(first, second), atom1_diagonal_distance(outer)));
    }

    {
        PD1 first;
        PD1 second;

        add_to_diagram(first, outer, 1.0);
        add_to_diagram(first, inner, 1.0);

        add_to_diagram(second, shifted, 1.0);

        const double value = W1_PD1(first, second);
        assert(value >= 0.0);
    }

    {
        Atom2 first(inner, outer);
        Atom2 second(short_interval, middle);

        const double product =
            atom1_strengthened_distance(first.left, second.left) +
            atom1_strengthened_distance(first.right, second.right);

        assert(close(atom2_product_distance_naive(first, second), product));

        const double diagonal_distance =
            atom1_strengthened_distance(first.left, first.right);

        assert(close(atom2_diagonal_distance_naive(first), diagonal_distance));
    }

    {
        Atom2 first(inner, outer);
        Atom2 second(short_interval, middle);

        const double naive = atom2_strengthened_distance_naive(first, second);

        WassersteinMemo memo;
        const double certified = atom2_strengthened_distance_certified(first, second, memo);

        assert(close(naive, certified));
    }

    {
        Atom2 first(inner, outer);
        Atom2 second(shifted, outer);

        PD2 diagram_first;
        PD2 diagram_second;

        add_to_diagram(diagram_first, first, 1.0);
        add_to_diagram(diagram_second, second, 1.0);

        const double expected =
            std::min(
                atom2_product_distance_naive(first, second),
                atom2_diagonal_distance_naive(first) + atom2_diagonal_distance_naive(second)
            );

        WassersteinMemo memo;

        assert(close(W1_PD2_naive(diagram_first, diagram_second), expected));
        assert(close(W1_PD2_certified(diagram_first, diagram_second, memo), expected));
    }

    {
        Atom2 first(inner, outer);
        Atom2 second(short_interval, middle);

        PD2 diagram_first;
        PD2 diagram_second;

        add_to_diagram(diagram_first, first, 1.0);
        add_to_diagram(diagram_first, second, 1.0);

        add_to_diagram(diagram_second, first, 1.0);

        const double naive = W1_PD2_naive(diagram_first, diagram_second);

        WassersteinMemo memo;
        const double certified = W1_PD2_certified(diagram_first, diagram_second, memo);

        assert(close(naive, certified));
        assert(naive >= -1.0e-12);
    }

    {
        Atom2 first(outer, short_interval);
        Atom2 second(inner, middle);

        WassersteinMemo memo;

        const double certified = atom2_strengthened_distance_certified(first, second, memo);
        const double diagonal_path =
            atom2_diagonal_distance_naive(first) + atom2_diagonal_distance_naive(second);

        const double product = atom2_product_distance_naive(first, second);

        assert(close(certified, std::min(product, diagonal_path)));
    }

    {
        VPD2 diagram;

        Atom2 atom(inner, outer);

        add_to_diagram(diagram, atom, 1.0);
        add_to_diagram(diagram, atom, -1.0);

        assert(close(W1_VPD2_to_zero_naive(diagram), 0.0));
        assert(close(W1_VPD2_to_zero_certified(diagram), 0.0));
    }

    {
        VPD1 first_order;
        add_to_diagram(first_order, inner, 1.0);
        add_to_diagram(first_order, outer, 1.0);

        VPD2 aggregate = B1(first_order, first_order);

        const double naive = W1_VPD2_to_zero_naive(aggregate);
        const double certified = W1_VPD2_to_zero_certified(aggregate);

        assert(close(naive, certified));
        assert(naive >= -1.0e-12);
    }

    {
        VPD2 diagram;

        Atom2 first(inner, outer);
        Atom2 second(shifted, outer);

        add_to_diagram(diagram, first, 1.0);
        add_to_diagram(diagram, second, -1.0);

        const double naive = W1_VPD2_to_zero_naive(diagram);
        const double certified = W1_VPD2_to_zero_certified(diagram);

        assert(close(naive, certified));
        assert(naive <= atom2_strengthened_distance_naive(first, second) + 1.0e-9);
    }

    std::cout << "test_wasserstein passed\n";
    return 0;
}