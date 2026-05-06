#ifndef VPD_HUNGARIAN_HPP
#define VPD_HUNGARIAN_HPP

#include <vector>

namespace vpd {

struct HungarianResult {
    double cost{};
    std::vector<int> row_to_col;
    std::vector<int> col_to_row;
};

class HungarianSolver {
public:
    HungarianResult solve(const std::vector<std::vector<double>>& cost) const;
    double solve_min_cost(const std::vector<std::vector<double>>& cost) const;
};

void validate_cost_matrix(const std::vector<std::vector<double>>& cost);

std::vector<std::vector<double>> make_square_cost_matrix(
    const std::vector<std::vector<double>>& off_diagonal_costs,
    const std::vector<double>& left_diagonal_costs,
    const std::vector<double>& right_diagonal_costs
);

}  // namespace vpd

#endif