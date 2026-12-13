#pragma once

#include <optional>

#include "slots/core/move_probabilities.hpp"
#include "slots/core/search_budget.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::tabu_search {

/** Hyperparameters controlling Tabu Search neighborhood sampling and memory tenure. */
class Params : public TrajectoryMoveParams {
public:
  Params() noexcept
      : TrajectoryMoveParams("Tabu", DEFAULT_TRAJECTORY_MOVE_PROBABILITIES) {}

  [[nodiscard]] auto num_iterations() const noexcept -> std::optional<int> {
    return num_iterations_;
  }
  [[nodiscard]] auto min_tenure() const noexcept -> int { return min_tenure_; }
  [[nodiscard]] auto max_tenure() const noexcept -> int { return max_tenure_; }
  [[nodiscard]] auto candidate_list_size() const noexcept -> int { return candidate_list_size_; }

  void set_num_iterations(std::optional<int> num_iterations) {
    require_optional_non_negative(num_iterations, "Tabu.num_iterations");
    num_iterations_ = num_iterations;
  }

  void set_min_tenure(int min_tenure) { set_tenure_bounds(min_tenure, max_tenure_); }

  void set_max_tenure(int max_tenure) { set_tenure_bounds(min_tenure_, max_tenure); }

  void set_tenure_bounds(int min_tenure, int max_tenure) {
    require_non_negative_bounds(min_tenure, max_tenure, TENURE_BOUNDS);
    min_tenure_ = min_tenure;
    max_tenure_ = max_tenure;
  }

  void set_candidate_list_size(int candidate_list_size) {
    require_positive(candidate_list_size, "Tabu.candidate_list_size");
    candidate_list_size_ = candidate_list_size;
  }

  void validate_stopping(const SearchBudget& budget, bool has_callback) const {
    validate_stopping_condition(
        num_iterations_.has_value(), budget, has_callback, "Tabu.num_iterations"
    );
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  static constexpr BoundsConstraint TENURE_BOUNDS{
      .owner_label = "Tabu",
      .lower_name = "min_tenure",
      .upper_name = "max_tenure",
      .strict_upper = false,
  };

  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iterations_ =
      500;                        // Number of Tabu Search iterations (nullopt = budget-only)
  int min_tenure_ = 7;            // Minimum tabu tenure in iterations
  int max_tenure_ = 15;           // Maximum tabu tenure in iterations
  int candidate_list_size_ = 64;  // Sampled candidates evaluated per iteration
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::tabu_search
