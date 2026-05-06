#include "../utils/diagrams.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace vpd;

namespace {

bool close(double first, double second) {
    return std::abs(first - second) < 1.0e-12;
}

}  // namespace

int main() {
    {
        Atom1 atom(0.2, 0.7);

        assert(close(atom.birth, 0.2));
        assert(close(atom.death, 0.7));
        assert(!is_zero_class(atom));
    }

    {
        Atom1 diagonal(0.4, 0.4);

        assert(is_zero_class(diagonal));

        VPD1 diagram;
        add_to_diagram(diagram, diagonal, 1.0);

        assert(diagram.empty());
    }

    {
        Atom1 outer(0.2, 0.8);
        Atom1 inner(0.3, 0.6);

        assert(preorder_atom1(inner, outer));
        assert(!preorder_atom1(outer, inner));
    }

    {
        Atom1 first(0.2, 0.5);
        Atom1 second(0.3, 0.7);

        assert(!preorder_atom1(first, second));
        assert(!preorder_atom1(second, first));
    }

    {
        Atom1 first(0.2, 0.7);
        Atom1 second(0.2, 0.7);

        assert(equivalent_atom1(first, second));

        Atom2 diagonal(first, second);
        assert(is_zero_class(diagonal));

        VPD2 diagram;
        add_to_diagram(diagram, diagonal, 3.0);

        assert(diagram.empty());
    }

    {
        Atom1 atom(0.2, 0.7);
        Atom2 diagonal(atom, atom);

        assert(is_zero_class(diagonal));

        VPD2 diagram;
        add_to_diagram(diagram, diagonal, 1.0);

        assert(diagram.empty());
    }

    {
        Atom1 outer(0.1, 0.9);
        Atom1 middle(0.2, 0.8);
        Atom1 inner(0.3, 0.6);

        assert(preorder_atom1(inner, middle));
        assert(preorder_atom1(middle, outer));
        assert(preorder_atom1(inner, outer));
    }

    {
        Atom1 a(0.2, 0.7);
        Atom1 b(0.3, 0.8);

        VPD1 diagram;
        add_to_diagram(diagram, a, 1.0);
        add_to_diagram(diagram, b, 2.0);
        add_to_diagram(diagram, a, -1.0);

        assert(support_size(diagram) == 1);
        assert(close(total_mass(diagram), 2.0));
        assert(close(total_abs_mass(diagram), 2.0));
    }

    {
        Atom1 a(0.2, 0.7);
        Atom1 b(0.3, 0.8);

        VPD1 first;
        VPD1 second;

        add_to_diagram(first, a, 2.0);
        add_to_diagram(second, a, 1.0);
        add_to_diagram(second, b, 5.0);

        VPD1 difference = subtract_diagrams(first, second);

        assert(support_size(difference) == 2);
        assert(close(difference.at(a), 1.0));
        assert(close(difference.at(b), -5.0));
    }

    {
        Atom1 a(0.2, 0.7);

        VPD1 diagram;
        add_to_diagram(diagram, a, 2.0);

        VPD1 scaled = scale_diagram(diagram, 0.5);

        assert(support_size(scaled) == 1);
        assert(close(scaled.at(a), 1.0));
    }

    {
        bool threw = false;

        try {
            Atom1 invalid(0.8, 0.2);
            (void)invalid;
        } catch (const std::invalid_argument&) {
            threw = true;
        }

        assert(threw);
    }

    {
        bool threw = false;

        try {
            Atom1 invalid(-0.1, 0.4);
            (void)invalid;
        } catch (const std::invalid_argument&) {
            threw = true;
        }

        assert(threw);
    }

    std::cout << "test_diagrams passed\n";
    return 0;
}