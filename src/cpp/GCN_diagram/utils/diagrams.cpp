#include "diagrams.hpp"

#include <iomanip>
#include <sstream>

namespace vpd {

namespace {

std::string atom1_key(const Atom1& atom) {
    std::ostringstream ss;
    ss << std::setprecision(17) << "A1(" << atom.birth << "," << atom.death << ")";
    return ss.str();
}

std::string hatom_pair_key(const HAtom& left, const HAtom& right) {
    std::ostringstream ss;
    ss << "H" << (left.level + 1) << "(" << left.key << "," << right.key << ")";
    return ss.str();
}

}  // namespace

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

bool HAtom::operator<(const HAtom& other) const {
    return std::tie(level, key) < std::tie(other.level, other.key);
}

bool HAtom::operator==(const HAtom& other) const {
    return level == other.level && key == other.key;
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

void validate_atom(const HAtom& atom) {
    if (atom.level <= 0) {
        throw std::invalid_argument("HAtom level must be positive.");
    }

    if (atom.key.empty()) {
        throw std::invalid_argument("HAtom key must be nonempty.");
    }

    if (atom.level == 1) {
        if (atom.left || atom.right) {
            throw std::invalid_argument("Level-one HAtom must not have children.");
        }

        validate_atom(atom.base);
        return;
    }

    if (!atom.left || !atom.right) {
        throw std::invalid_argument("Higher-order HAtom must have two children.");
    }

    if (atom.left->level != atom.level - 1 || atom.right->level != atom.level - 1) {
        throw std::invalid_argument("Higher-order HAtom children have inconsistent levels.");
    }

    validate_atom(*atom.left);
    validate_atom(*atom.right);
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

bool preorder_atom2(const Atom2& first, const Atom2& second) {
    validate_atom(first);
    validate_atom(second);

    return preorder_atom1(second.left, first.left) &&
           preorder_atom1(first.right, second.right);
}

bool preorder_hatom(const HAtom& first, const HAtom& second) {
    validate_atom(first);
    validate_atom(second);

    if (first.level != second.level) {
        throw std::invalid_argument("Cannot compare HAtoms of different levels.");
    }

    if (first.level == 1) {
        return preorder_atom1(first.base, second.base);
    }

    return preorder_hatom(*second.left, *first.left) &&
           preorder_hatom(*first.right, *second.right);
}

bool equivalent_atom1(const Atom1& first, const Atom1& second) {
    return preorder_atom1(first, second) && preorder_atom1(second, first);
}

bool equivalent_hatom(const HAtom& first, const HAtom& second) {
    return preorder_hatom(first, second) && preorder_hatom(second, first);
}

bool is_zero_class(const Atom1& atom) {
    validate_atom(atom);
    return std::abs(atom.death - atom.birth) <= filtration_tolerance();
}

bool is_zero_class(const Atom2& atom) {
    validate_atom(atom);
    return equivalent_atom1(atom.left, atom.right);
}

bool is_zero_class(const HAtom& atom) {
    validate_atom(atom);

    if (atom.level == 1) {
        return is_zero_class(atom.base);
    }

    return equivalent_hatom(*atom.left, *atom.right);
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

HAtom make_hatom_base(const Atom1& atom) {
    validate_atom(atom);

    HAtom result;
    result.level = 1;
    result.base = atom;
    result.key = atom1_key(atom);
    return result;
}

HAtom make_hatom_pair(const HAtom& left, const HAtom& right) {
    validate_atom(left);
    validate_atom(right);

    if (left.level != right.level) {
        throw std::invalid_argument("Cannot pair HAtoms of different levels.");
    }

    HAtom result;
    result.level = left.level + 1;
    result.left = std::make_shared<HAtom>(left);
    result.right = std::make_shared<HAtom>(right);
    result.key = hatom_pair_key(left, right);

    validate_atom(result);
    return result;
}

HDiagram lift_pd1_to_hdiagram(const PD1& diagram) {
    HDiagram lifted;

    for (const auto& [atom, coefficient] : diagram) {
        add_to_diagram(lifted, make_hatom_base(atom), coefficient);
    }

    clean_diagram(lifted);
    return lifted;
}

std::ostream& operator<<(std::ostream& os, const Atom1& atom) {
    os << "(" << std::setprecision(17) << atom.birth << "," << atom.death << ")";
    return os;
}

std::ostream& operator<<(std::ostream& os, const Atom2& atom) {
    os << "(" << atom.left << "," << atom.right << ")";
    return os;
}

std::ostream& operator<<(std::ostream& os, const HAtom& atom) {
    os << atom.key;
    return os;
}

}  // namespace vpd