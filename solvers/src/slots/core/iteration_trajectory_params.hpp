#pragma once

#include <optional>
#include <string_view>

#include "slots/core/move_probabilities.hpp"
#include "slots/core/search_budget.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots {

/** Non-polymorphic mixin for iteration-bounded trajectory solver hyperparameters. */
class IterationTrajectoryParams : public TrajectoryMoveParams {
public:
  [[nodiscard]] auto num_iterations() const noexcept -> std::optional<int> {
    return num_iterations_;
  }

  void set_num_iterations(std::optional<int> num_iterations) {
    require_optional_non_negative(num_iterations, num_iterations_label_);
    num_iterations_ = num_iterations;
  }

  void validate_stopping(const SearchBudget& budget, bool has_callback) const {
    validate_stopping_condition(
        num_iterations_.has_value(), budget, has_callback, num_iterations_label_
    );
  }

  friend auto operator==(
      const IterationTrajectoryParams&,
      const IterationTrajectoryParams&
  ) noexcept -> bool = default;

protected:
  constexpr IterationTrajectoryParams(
      std::string_view owner_label,
      std::optional<int> default_num_iterations,
      std::string_view num_iterations_label,
      MoveProbabilities move_probabilities = DEFAULT_TRAJECTORY_MOVE_PROBABILITIES
  ) noexcept
      : TrajectoryMoveParams(owner_label, move_probabilities),
        num_iterations_label_(num_iterations_label),
        num_iterations_(default_num_iterations) {}

private:
  std::string_view num_iterations_label_;
  std::optional<int> num_iterations_;
};

}  // namespace cetp::slots
