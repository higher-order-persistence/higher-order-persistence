#include "hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace vpd {

namespace {

bool is_valid_cost(double value) {
    return std::isfinite(value) && value >= 0.0;
}

double maximum_valid_cost(
    const std::vector<std::vector<double>>& off_diagonal_costs,
    const std::vector<double>& left_diagonal_costs,
    const std::vector<double>& right_diagonal_costs
) {
    double maximum = 0.0;

    for (const auto& row : off_diagonal_costs) {
        for (double value : row) {
            if (!is_valid_cost(value)) {
                throw std::invalid_argument("Off-diagonal costs must be finite and nonnegative.");
            }
            maximum = std::max(maximum, value);
        }
    }

    for (double value : left_diagonal_costs) {
        if (!is_valid_cost(value)) {
            throw std::invalid_argument("Left diagonal costs must be finite and nonnegative.");
        }
        maximum = std::max(maximum, value);
    }

    for (double value : right_diagonal_costs) {
        if (!is_valid_cost(value)) {
            throw std::invalid_argument("Right diagonal costs must be finite and nonnegative.");
        }
        maximum = std::max(maximum, value);
    }

    return maximum;
}

}  // namespace

void validate_cost_matrix(const std::vector<std::vector<double>>& cost) {
    if (cost.empty()) {
        return;
    }

    const std::size_t n = cost.size();

    for (const auto& row : cost) {
        if (row.size() != n) {
            throw std::invalid_argument("Hungarian solver requires a square cost matrix.");
        }

        for (double value : row) {
            if (!is_valid_cost(value)) {
                throw std::invalid_argument("Cost matrix entries must be finite and nonnegative.");
            }
        }
    }
}

HungarianResult HungarianSolver::solve(const std::vector<std::vector<double>>& cost) const {
    validate_cost_matrix(cost);

    if (cost.empty()) {
        return HungarianResult{0.0, {}, {}};
    }

    const int n = static_cast<int>(cost.size());

    std::vector<double> u(n + 1, 0.0);
    std::vector<double> v(n + 1, 0.0);
    std::vector<int> p(n + 1, 0);
    std::vector<int> way(n + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;

        std::vector<double> minv(n + 1, std::numeric_limits<double>::infinity());
        std::vector<char> used(n + 1, false);

        do {
            used[j0] = true;
            const int i0 = p[j0];

            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;

            for (int j = 1; j <= n; ++j) {
                if (used[j]) {
                    continue;
                }

                const double reduced_cost = cost[i0 - 1][j - 1] - u[i0] - v[j];

                if (reduced_cost < minv[j]) {
                    minv[j] = reduced_cost;
                    way[j] = j0;
                }

                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }

            if (!std::isfinite(delta)) {
                throw std::logic_error("Hungarian solver encountered no augmenting column.");
            }

            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }

            j0 = j1;
        } while (p[j0] != 0);

        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    HungarianResult result;
    result.row_to_col.assign(n, -1);
    result.col_to_row.assign(n, -1);

    for (int j = 1; j <= n; ++j) {
        if (p[j] != 0) {
            const int row = p[j] - 1;
            const int col = j - 1;
            result.row_to_col[row] = col;
            result.col_to_row[col] = row;
        }
    }

    result.cost = 0.0;

    for (int row = 0; row < n; ++row) {
        const int col = result.row_to_col[row];

        if (col < 0) {
            throw std::logic_error("Hungarian solver produced an incomplete assignment.");
        }

        result.cost += cost[row][col];
    }

    return result;
}

double HungarianSolver::solve_min_cost(const std::vector<std::vector<double>>& cost) const {
    return solve(cost).cost;
}

std::vector<std::vector<double>> make_square_cost_matrix(
    const std::vector<std::vector<double>>& off_diagonal_costs,
    const std::vector<double>& left_diagonal_costs,
    const std::vector<double>& right_diagonal_costs
) {
    const std::size_t m = left_diagonal_costs.size();
    const std::size_t ell = right_diagonal_costs.size();

    if (off_diagonal_costs.size() != m) {
        throw std::invalid_argument("Off-diagonal cost matrix has wrong number of rows.");
    }

    for (const auto& row : off_diagonal_costs) {
        if (row.size() != ell) {
            throw std::invalid_argument("Off-diagonal cost matrix has wrong number of columns.");
        }
    }

    if (m == 0 && ell == 0) {
        return {};
    }

    const double max_cost =
        maximum_valid_cost(off_diagonal_costs, left_diagonal_costs, right_diagonal_costs);

    const double forbidden = 1.0e12 * (1.0 + max_cost);

    const std::size_t n = m + ell;
    std::vector<std::vector<double>> cost(n, std::vector<double>(n, 0.0));

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < ell; ++j) {
            cost[i][j] = off_diagonal_costs[i][j];
        }
    }

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            cost[i][ell + j] = (i == j) ? left_diagonal_costs[i] : forbidden;
        }
    }

    for (std::size_t i = 0; i < ell; ++i) {
        for (std::size_t j = 0; j < ell; ++j) {
            cost[m + i][j] = (i == j) ? right_diagonal_costs[i] : forbidden;
        }
    }

    for (std::size_t i = 0; i < ell; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            cost[m + i][ell + j] = 0.0;
        }
    }

    return cost;
}

}  // namespace vpd