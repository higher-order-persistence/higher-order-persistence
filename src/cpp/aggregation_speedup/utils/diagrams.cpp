#include "diagrams.hpp"

#include <iomanip>

namespace vpd {

Atom1::Atom1(double birth_value, double death_value)
    : birth(birth_value), death(death_value) {
    validate_atom(*this);
}

Atom2::Atom2(const Atom1& left_value, const Atom1& right_value)
    : left(left_value), right(right_value) {
    validate_atom(*this);
}

bool Atom1::operator<(const Atom1& other) const {
    return std::tie(birth, death) < std::tie(other.birth, other.death);
}

bool Atom1::operator==(const Atom1& other) const {
    return birth == other.birth && death == other.death;
}

bool Atom2::operator<(const Atom2& other) const {
    return std::tie(left, right) < std::tie(other.left, other.right);
}

bool Atom2::operator==(const Atom2& other) const {
    return left == other.left && right == other.right;
}

double coefficient_tolerance() {
    return kCoefficientTolerance;
}

double filtration_tolerance() {
    return kFiltrationTolerance;
}

bool is_finite(double x) {
    return std::isfinite(x);
}

void validate_atom(const Atom1& atom) {
    if (!is_finite(atom.birth) || !is_finite(atom.death)) {
        throw std::invalid_argument("Atom1 coordinates must be finite.");
    }

    if (atom.birth < -filtration_tolerance() || atom.birth > 1.0 + filtration_tolerance() ||
        atom.death < -filtration_tolerance() || atom.death > 1.0 + filtration_tolerance()) {
        throw std::invalid_argument("Atom1 coordinates must lie in [0,1].");
    }

    if (atom.birth > atom.death + filtration_tolerance()) {
        throw std::invalid_argument("Atom1 must satisfy birth <= death.");
    }
}

void validate_atom(const Atom2& atom) {
    validate_atom(atom.left);
    validate_atom(atom.right);
}

bool preorder_base(double x, double y) {
    if (!is_finite(x) || !is_finite(y)) {
        throw std::invalid_argument("Preorder arguments must be finite.");
    }

    return x <= y;
}

bool preorder_atom1(const Atom1& first, const Atom1& second) {
    validate_atom(first);
    validate_atom(second);

    return preorder_base(second.birth, first.birth) &&
           preorder_base(first.death, second.death);
}

bool equivalent_atom1(const Atom1& first, const Atom1& second) {
    return preorder_atom1(first, second) && preorder_atom1(second, first);
}

bool is_zero_class(const Atom1& atom) {
    validate_atom(atom);
    return std::abs(atom.death - atom.birth) <= filtration_tolerance();
}

bool is_zero_class(const Atom2& atom) {
    validate_atom(atom);
    return equivalent_atom1(atom.left, atom.right);
}

double persistence_length(const Atom1& atom) {
    validate_atom(atom);
    return atom.death - atom.birth;
}

VPD1 prune_low_persistence(const VPD1& diagram, double min_persistence) {
    if (!is_finite(min_persistence) || min_persistence < 0.0) {
        throw std::invalid_argument("Minimum persistence must be finite and nonnegative.");
    }

    VPD1 pruned;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (persistence_length(atom) + filtration_tolerance() >= min_persistence) {
            add_to_diagram(pruned, atom, coefficient);
        }
    }

    clean_diagram(pruned);
    return pruned;
}

std::ostream& operator<<(std::ostream& os, const Atom1& atom) {
    os << "(" << std::setprecision(17) << atom.birth << "," << atom.death << ")";
    return os;
}

std::ostream& operator<<(std::ostream& os, const Atom2& atom) {
    os << "(" << atom.left << "," << atom.right << ")";
    return os;
}

}  // namespace vpd