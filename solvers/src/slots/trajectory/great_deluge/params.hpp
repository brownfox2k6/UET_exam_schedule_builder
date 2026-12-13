#pragma once

#include <optional>

#include "slots/core/move_probabilities.hpp"
#include "slots/core/search_budget.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::great_deluge {

/** Hyperparameters controlling Great Deluge acceptance boundary and move sampling. */
class Params : public TrajectoryMoveParams {
public:
  Params() noexcept
      : TrajectoryMoveParams("GD", DEFAULT_TRAJECTORY_MOVE_PROBABILITIES) {}

  [[nodiscard]] auto num_iterations() const noexcept -> std::optional<int> {
    return num_iterations_;
  }
  [[nodiscard]] auto initial_level_factor() const noexcept -> double {
    return initial_level_factor_;
  }

  void set_num_iterations(std::optional<int> num_iterations) {
    require_optional_non_negative(num_iterations, "GD.num_iterations");
    num_iterations_ = num_iterations;
  }

  void set_initial_level_factor(double initial_level_factor) {
    require_finite_at_least(initial_level_factor, 1.0, "GD.initial_level_factor");
    initial_level_factor_ = initial_level_factor;
  }

  void validate_stopping(const SearchBudget& budget, bool has_callback) const {
    validate_stopping_condition(
        num_iterations_.has_value(), budget, has_callback, "GD.num_iterations"
    );
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iterations_ = 10'000;  // Max GD iterations (nullopt = budget-only)
  double initial_level_factor_ = 1.05;  // Initial water level multiplier over initial penalty
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::great_deluge
