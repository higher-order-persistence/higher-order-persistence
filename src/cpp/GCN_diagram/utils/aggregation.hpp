#ifndef VPD_AGGREGATION_HPP
#define VPD_AGGREGATION_HPP

#include "diagrams.hpp"

#include <complex>
#include <functional>
#include <map>
#include <vector>

namespace vpd {

Atom2 pair_atom1(const Atom1& first, const Atom1& second);

VPD2 B1(const VPD1& first, const VPD1& second);

VPD2 A1_sum_explicit(const std::vector<VPD1>& diagrams);

VPD2 mean_A1_explicit(const std::vector<VPD1>& diagrams);

HAtom pair_hatom(const HAtom& first, const HAtom& second);

HDiagram B_higher_order(const HDiagram& first, const HDiagram& second);

HDiagram A_sum_higher_order_explicit(const std::vector<HDiagram>& diagrams);

HDiagram mean_higher_order_explicit(const std::vector<HDiagram>& diagrams);

double default_phase_atom1(const Atom1& atom);

double coboundary_phase(
    const Atom1& first,
    const Atom1& second,
    const std::function<double(const Atom1&)>& phase
);

std::complex<double> character_from_exponent(double exponent);

std::complex<double> harmonic_B1_pairwise_reference(
    const VPD1& first,
    const VPD1& second,
    const std::function<double(const Atom1&)>& phase
);

std::map<Atom1, double> zeta_lower_sums(const VPD1& diagram);

std::map<Atom1, double> zeta_upper_sums(const VPD1& diagram);

double coboundary_exponent_B1(
    const VPD1& diagram,
    const std::function<double(const Atom1&)>& phase
);

std::complex<double> harmonic_B1_zeta(
    const VPD1& diagram,
    const std::function<double(const Atom1&)>& phase
);

std::complex<double> A1_sum_harmonic_zeta(
    const std::vector<VPD1>& diagrams,
    const std::function<double(const Atom1&)>& phase
);

std::complex<double> mean_A1_harmonic_zeta(
    const std::vector<VPD1>& diagrams,
    const std::function<double(const Atom1&)>& phase
);

}  // namespace vpd

#endif