#ifndef VPD_DIAGRAMS_HPP
#define VPD_DIAGRAMS_HPP

#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace vpd {

constexpr double kCoefficientTolerance = 1.0e-12;
constexpr double kFiltrationTolerance = 1.0e-12;

struct Atom1 {
    double birth{};
    double death{};

    Atom1() = default;
    Atom1(double birth_value, double death_value);

    bool operator<(const Atom1& other) const;
    bool operator==(const Atom1& other) const;
};

struct Atom2 {
    Atom1 left;
    Atom1 right;

    Atom2() = default;
    Atom2(const Atom1& left_value, const Atom1& right_value);

    bool operator<(const Atom2& other) const;
    bool operator==(const Atom2& other) const;
};

struct HAtom {
    int level{};
    Atom1 base;
    std::shared_ptr<const HAtom> left;
    std::shared_ptr<const HAtom> right;
    std::string key;

    HAtom() = default;

    bool operator<(const HAtom& other) const;
    bool operator==(const HAtom& other) const;
};

template <class Atom>
using Diagram = std::map<Atom, double>;

using PD1 = Diagram<Atom1>;
using VPD1 = Diagram<Atom1>;
using PD2 = Diagram<Atom2>;
using VPD2 = Diagram<Atom2>;

using HDiagram = Diagram<HAtom>;

double coefficient_tolerance();
double filtration_tolerance();
bool is_finite(double x);

void validate_atom(const Atom1& atom);
void validate_atom(const Atom2& atom);
void validate_atom(const HAtom& atom);

bool preorder_base(double x, double y);
bool preorder_atom1(const Atom1& first, const Atom1& second);
bool preorder_atom2(const Atom2& first, const Atom2& second);
bool preorder_hatom(const HAtom& first, const HAtom& second);

bool equivalent_atom1(const Atom1& first, const Atom1& second);
bool equivalent_hatom(const HAtom& first, const HAtom& second);

bool is_zero_class(const Atom1& atom);
bool is_zero_class(const Atom2& atom);
bool is_zero_class(const HAtom& atom);

double persistence_length(const Atom1& atom);
VPD1 prune_low_persistence(const VPD1& diagram, double min_persistence);

HAtom make_hatom_base(const Atom1& atom);
HAtom make_hatom_pair(const HAtom& left, const HAtom& right);
HDiagram lift_pd1_to_hdiagram(const PD1& diagram);

template <class Atom>
void add_to_diagram(Diagram<Atom>& diagram, const Atom& atom, double coefficient) {
    validate_atom(atom);

    if (!is_finite(coefficient)) {
        throw std::invalid_argument("Diagram coefficient must be finite.");
    }

    if (std::abs(coefficient) <= coefficient_tolerance()) {
        return;
    }

    if (is_zero_class(atom)) {
        return;
    }

    diagram[atom] += coefficient;

    if (std::abs(diagram[atom]) <= coefficient_tolerance()) {
        diagram.erase(atom);
    }
}

template <class Atom>
Diagram<Atom> add_diagrams(const Diagram<Atom>& first, const Diagram<Atom>& second) {
    Diagram<Atom> result = first;

    for (const auto& [atom, coefficient] : second) {
        add_to_diagram(result, atom, coefficient);
    }

    return result;
}

template <class Atom>
Diagram<Atom> subtract_diagrams(const Diagram<Atom>& first, const Diagram<Atom>& second) {
    Diagram<Atom> result = first;

    for (const auto& [atom, coefficient] : second) {
        add_to_diagram(result, atom, -coefficient);
    }

    return result;
}

template <class Atom>
Diagram<Atom> scale_diagram(const Diagram<Atom>& diagram, double scalar) {
    if (!is_finite(scalar)) {
        throw std::invalid_argument("Scale factor must be finite.");
    }

    Diagram<Atom> result;

    for (const auto& [atom, coefficient] : diagram) {
        add_to_diagram(result, atom, scalar * coefficient);
    }

    return result;
}

template <class Atom>
void clean_diagram(Diagram<Atom>& diagram) {
    std::vector<Atom> atoms_to_remove;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (!is_finite(coefficient)) {
            throw std::invalid_argument("Diagram coefficient must be finite.");
        }

        if (std::abs(coefficient) <= coefficient_tolerance() || is_zero_class(atom)) {
            atoms_to_remove.push_back(atom);
        }
    }

    for (const Atom& atom : atoms_to_remove) {
        diagram.erase(atom);
    }
}

template <class Atom>
std::size_t support_size(const Diagram<Atom>& diagram) {
    return diagram.size();
}

template <class Atom>
double total_mass(const Diagram<Atom>& diagram) {
    double total = 0.0;

    for (const auto& [atom, coefficient] : diagram) {
        total += coefficient;
    }

    return total;
}

template <class Atom>
double total_abs_mass(const Diagram<Atom>& diagram) {
    double total = 0.0;

    for (const auto& [atom, coefficient] : diagram) {
        total += std::abs(coefficient);
    }

    return total;
}

template <class Atom>
bool is_zero_diagram(const Diagram<Atom>& diagram) {
    return diagram.empty();
}

std::ostream& operator<<(std::ostream& os, const Atom1& atom);
std::ostream& operator<<(std::ostream& os, const Atom2& atom);
std::ostream& operator<<(std::ostream& os, const HAtom& atom);

}  // namespace vpd

#endif