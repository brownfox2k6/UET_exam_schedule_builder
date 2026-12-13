#pragma once

#include <optional>

#include "slots/core/move_probabilities.hpp"
#include "slots/core/search_budget.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::late_acceptance {

/** Hyperparameters controlling Late Acceptance Hill Climbing fitness history and sampling. */
class Params : public TrajectoryMoveParams {
public:
  Params() noexcept
      : TrajectoryMoveParams("LAHC", DEFAULT_TRAJECTORY_MOVE_PROBABILITIES) {}

  [[nodiscard]] auto num_iterations() const noexcept -> std::optional<int> {
    return num_iterations_;
  }
  [[nodiscard]] auto history_length() const noexcept -> int { return history_length_; }

  void set_num_iterations(std::optional<int> num_iterations) {
    require_optional_non_negative(num_iterations, "LAHC.num_iterations");
    num_iterations_ = num_iterations;
  }

  void set_history_length(int history_length) {
    require_positive(history_length, "LAHC.history_length");
    history_length_ = history_length;
  }

  void validate_stopping(const SearchBudget& budget, bool has_callback) const {
    validate_stopping_condition(
        num_iterations_.has_value(), budget, has_callback, "LAHC.num_iterations"
    );
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iterations_ = 10'000;  // Max LAHC iterations (nullopt = budget-only)
  int history_length_ = 50;                     // Circular fitness comparison buffer length
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::late_acceptance
