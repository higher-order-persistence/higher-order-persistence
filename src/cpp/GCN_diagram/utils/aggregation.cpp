#include "aggregation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vpd {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

void require_phase(const std::function<double(const Atom1&)>& phase) {
    if (!phase) {
        throw std::invalid_argument("A valid phase function is required.");
    }
}

void require_nonempty(const std::vector<VPD1>& diagrams, const char* name) {
    if (diagrams.empty()) {
        throw std::invalid_argument(std::string(name) + " requires at least one diagram.");
    }
}

void require_nonempty_hdiagram(const std::vector<HDiagram>& diagrams, const char* name) {
    if (diagrams.empty()) {
        throw std::invalid_argument(std::string(name) + " requires at least one diagram.");
    }
}

int diagram_level(const HDiagram& diagram) {
    int level = 0;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (!is_finite(coefficient)) {
            throw std::invalid_argument("Diagram coefficient must be finite.");
        }

        if (level == 0) {
            level = atom.level;
        } else if (atom.level != level) {
            throw std::invalid_argument("All HAtoms in one HDiagram must have the same level.");
        }
    }

    return level;
}

void require_matching_hdiagram_levels(const HDiagram& first, const HDiagram& second) {
    const int first_level = diagram_level(first);
    const int second_level = diagram_level(second);

    if (first_level != 0 && second_level != 0 && first_level != second_level) {
        throw std::invalid_argument("Higher-order aggregation requires matching atom levels.");
    }
}

void require_compatible_hdiagram_levels(const std::vector<HDiagram>& diagrams) {
    int level = 0;

    for (const HDiagram& diagram : diagrams) {
        const int current_level = diagram_level(diagram);

        if (current_level == 0) {
            continue;
        }

        if (level == 0) {
            level = current_level;
        } else if (current_level != level) {
            throw std::invalid_argument("All HDiagrams must have the same nonzero atom level.");
        }
    }
}

class FenwickTree {
public:
    explicit FenwickTree(std::size_t size) : tree_(size + 1, 0.0) {}

    void add(std::size_t index_zero_based, double value) {
        std::size_t index = index_zero_based + 1;
        while (index < tree_.size()) {
            tree_[index] += value;
            index += index & -index;
        }
    }

    double prefix_sum(std::size_t index_zero_based) const {
        double result = 0.0;
        std::size_t index = index_zero_based + 1;
        while (index > 0) {
            result += tree_[index];
            index -= index & -index;
        }
        return result;
    }

    double suffix_sum(std::size_t index_zero_based) const {
        if (tree_.size() <= 1) {
            return 0.0;
        }

        const double total = prefix_sum(tree_.size() - 2);
        const double below = index_zero_based == 0 ? 0.0 : prefix_sum(index_zero_based - 1);
        return total - below;
    }

private:
    std::vector<double> tree_;
};

struct WeightedAtom1 {
    Atom1 atom;
    double coefficient{};
};

std::vector<WeightedAtom1> weighted_atoms(const VPD1& diagram) {
    std::vector<WeightedAtom1> atoms;
    atoms.reserve(diagram.size());

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (!is_finite(coefficient)) {
            throw std::invalid_argument("Diagram coefficient must be finite.");
        }

        atoms.push_back({atom, coefficient});
    }

    return atoms;
}

std::vector<double> sorted_unique_deaths(const VPD1& diagram) {
    std::vector<double> deaths;
    deaths.reserve(diagram.size());

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);
        (void)coefficient;
        deaths.push_back(atom.death);
    }

    std::sort(deaths.begin(), deaths.end());
    deaths.erase(std::unique(deaths.begin(), deaths.end()), deaths.end());

    return deaths;
}

std::size_t compressed_death_index(const std::vector<double>& deaths, double death) {
    auto it = std::lower_bound(deaths.begin(), deaths.end(), death);

    if (it == deaths.end() || *it != death) {
        throw std::logic_error("Death coordinate was not present in compression map.");
    }

    return static_cast<std::size_t>(std::distance(deaths.begin(), it));
}

}  // namespace

Atom2 pair_atom1(const Atom1& first, const Atom1& second) {
    return Atom2(first, second);
}

VPD2 B1(const VPD1& first, const VPD1& second) {
    VPD2 result;

    for (const auto& [u, coeff_u] : first) {
        validate_atom(u);

        for (const auto& [v, coeff_v] : second) {
            validate_atom(v);

            if (preorder_atom1(u, v)) {
                add_to_diagram(result, Atom2(u, v), coeff_u * coeff_v);
            }
        }
    }

    clean_diagram(result);
    return result;
}

VPD2 A1_sum_explicit(const std::vector<VPD1>& diagrams) {
    VPD2 result;

    for (const VPD1& diagram : diagrams) {
        VPD2 term = B1(diagram, diagram);
        result = add_diagrams(result, term);
    }

    clean_diagram(result);
    return result;
}

VPD2 mean_A1_explicit(const std::vector<VPD1>& diagrams) {
    require_nonempty(diagrams, "mean_A1_explicit");

    VPD2 result = A1_sum_explicit(diagrams);
    result = scale_diagram(result, 1.0 / static_cast<double>(diagrams.size()));
    clean_diagram(result);

    return result;
}

HAtom pair_hatom(const HAtom& first, const HAtom& second) {
    return make_hatom_pair(first, second);
}

HDiagram B_higher_order(const HDiagram& first, const HDiagram& second) {
    require_matching_hdiagram_levels(first, second);

    HDiagram result;

    for (const auto& [u, coeff_u] : first) {
        validate_atom(u);

        if (!is_finite(coeff_u)) {
            throw std::invalid_argument("Diagram coefficient must be finite.");
        }

        for (const auto& [v, coeff_v] : second) {
            validate_atom(v);

            if (!is_finite(coeff_v)) {
                throw std::invalid_argument("Diagram coefficient must be finite.");
            }

            if (u.level != v.level) {
                throw std::invalid_argument("B_higher_order encountered atoms with different levels.");
            }

            if (preorder_hatom(u, v)) {
                add_to_diagram(result, make_hatom_pair(u, v), coeff_u * coeff_v);
            }
        }
    }

    clean_diagram(result);
    return result;
}

HDiagram A_sum_higher_order_explicit(const std::vector<HDiagram>& diagrams) {
    require_compatible_hdiagram_levels(diagrams);

    HDiagram result;

    for (const HDiagram& diagram : diagrams) {
        HDiagram term = B_higher_order(diagram, diagram);
        result = add_diagrams(result, term);
    }

    clean_diagram(result);
    return result;
}

HDiagram mean_higher_order_explicit(const std::vector<HDiagram>& diagrams) {
    require_nonempty_hdiagram(diagrams, "mean_higher_order_explicit");
    require_compatible_hdiagram_levels(diagrams);

    HDiagram result = A_sum_higher_order_explicit(diagrams);
    result = scale_diagram(result, 1.0 / static_cast<double>(diagrams.size()));
    clean_diagram(result);

    return result;
}

double default_phase_atom1(const Atom1& atom) {
    validate_atom(atom);
    return kTwoPi * (atom.death - atom.birth);
}

double coboundary_phase(
    const Atom1& first,
    const Atom1& second,
    const std::function<double(const Atom1&)>& phase
) {
    require_phase(phase);
    validate_atom(first);
    validate_atom(second);

    const double first_phase = phase(first);
    const double second_phase = phase(second);

    if (!is_finite(first_phase) || !is_finite(second_phase)) {
        throw std::invalid_argument("Phase values must be finite.");
    }

    return second_phase - first_phase;
}

std::complex<double> character_from_exponent(double exponent) {
    if (!is_finite(exponent)) {
        throw std::invalid_argument("Character exponent must be finite.");
    }

    return std::exp(std::complex<double>(0.0, exponent));
}

std::complex<double> harmonic_B1_pairwise_reference(
    const VPD1& first,
    const VPD1& second,
    const std::function<double(const Atom1&)>& phase
) {
    require_phase(phase);

    double exponent = 0.0;

    for (const auto& [u, coeff_u] : first) {
        validate_atom(u);

        for (const auto& [v, coeff_v] : second) {
            validate_atom(v);

            if (preorder_atom1(u, v)) {
                const Atom2 atom(u, v);

                if (!is_zero_class(atom)) {
                    exponent += coeff_u * coeff_v * coboundary_phase(u, v, phase);
                }
            }
        }
    }

    return character_from_exponent(exponent);
}

std::map<Atom1, double> zeta_lower_sums(const VPD1& diagram) {
    std::map<Atom1, double> result;

    if (diagram.empty()) {
        return result;
    }

    std::vector<WeightedAtom1> atoms = weighted_atoms(diagram);
    const std::vector<double> deaths = sorted_unique_deaths(diagram);
    FenwickTree fenwick(deaths.size());

    std::sort(
        atoms.begin(),
        atoms.end(),
        [](const WeightedAtom1& a, const WeightedAtom1& b) {
            if (a.atom.birth != b.atom.birth) {
                return a.atom.birth > b.atom.birth;
            }
            return a.atom.death < b.atom.death;
        }
    );

    std::size_t i = 0;
    while (i < atoms.size()) {
        const double current_birth = atoms[i].atom.birth;

        std::size_t j = i;
        while (j < atoms.size() && atoms[j].atom.birth == current_birth) {
            ++j;
        }

        for (std::size_t k = i; k < j; ++k) {
            const std::size_t death_index = compressed_death_index(deaths, atoms[k].atom.death);
            fenwick.add(death_index, atoms[k].coefficient);
        }

        for (std::size_t k = i; k < j; ++k) {
            const std::size_t death_index = compressed_death_index(deaths, atoms[k].atom.death);
            result[atoms[k].atom] = fenwick.prefix_sum(death_index);
        }

        i = j;
    }

    return result;
}

std::map<Atom1, double> zeta_upper_sums(const VPD1& diagram) {
    std::map<Atom1, double> result;

    if (diagram.empty()) {
        return result;
    }

    std::vector<WeightedAtom1> atoms = weighted_atoms(diagram);
    const std::vector<double> deaths = sorted_unique_deaths(diagram);
    FenwickTree fenwick(deaths.size());

    std::sort(
        atoms.begin(),
        atoms.end(),
        [](const WeightedAtom1& a, const WeightedAtom1& b) {
            if (a.atom.birth != b.atom.birth) {
                return a.atom.birth < b.atom.birth;
            }
            return a.atom.death > b.atom.death;
        }
    );

    std::size_t i = 0;
    while (i < atoms.size()) {
        const double current_birth = atoms[i].atom.birth;

        std::size_t j = i;
        while (j < atoms.size() && atoms[j].atom.birth == current_birth) {
            ++j;
        }

        for (std::size_t k = i; k < j; ++k) {
            const std::size_t death_index = compressed_death_index(deaths, atoms[k].atom.death);
            fenwick.add(death_index, atoms[k].coefficient);
        }

        for (std::size_t k = i; k < j; ++k) {
            const std::size_t death_index = compressed_death_index(deaths, atoms[k].atom.death);
            result[atoms[k].atom] = fenwick.suffix_sum(death_index);
        }

        i = j;
    }

    return result;
}

double coboundary_exponent_B1(
    const VPD1& diagram,
    const std::function<double(const Atom1&)>& phase
) {
    require_phase(phase);

    const std::map<Atom1, double> lower = zeta_lower_sums(diagram);
    const std::map<Atom1, double> upper = zeta_upper_sums(diagram);

    double exponent = 0.0;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        const double atom_phase = phase(atom);
        if (!is_finite(atom_phase)) {
            throw std::invalid_argument("Phase values must be finite.");
        }

        exponent += atom_phase * coefficient * lower.at(atom);
        exponent -= atom_phase * coefficient * upper.at(atom);
    }

    return exponent;
}

std::complex<double> harmonic_B1_zeta(
    const VPD1& diagram,
    const std::function<double(const Atom1&)>& phase
) {
    return character_from_exponent(coboundary_exponent_B1(diagram, phase));
}

std::complex<double> A1_sum_harmonic_zeta(
    const std::vector<VPD1>& diagrams,
    const std::function<double(const Atom1&)>& phase
) {
    require_phase(phase);

    double exponent = 0.0;

    for (const VPD1& diagram : diagrams) {
        exponent += coboundary_exponent_B1(diagram, phase);
    }

    return character_from_exponent(exponent);
}

std::complex<double> mean_A1_harmonic_zeta(
    const std::vector<VPD1>& diagrams,
    const std::function<double(const Atom1&)>& phase
) {
    require_nonempty(diagrams, "mean_A1_harmonic_zeta");
    require_phase(phase);

    double exponent = 0.0;

    for (const VPD1& diagram : diagrams) {
        exponent += coboundary_exponent_B1(diagram, phase);
    }

    exponent /= static_cast<double>(diagrams.size());

    return character_from_exponent(exponent);
}

}  // namespace vpd