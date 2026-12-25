#pragma once

#include <optional>
#include <string_view>

#include "slots/core/search_budget.hpp"
#include "slots/trajectory/common/move_probabilities.hpp"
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

  [[nodiscard]] auto has_finite_stopping_limit() const noexcept -> bool {
    return num_iterations_.has_value();
  }

  [[nodiscard]] auto stopping_parameter_label() const noexcept -> std::string_view {
    return num_iterations_label_;
  }

  void validate_stopping(const SearchBudget& budget, bool has_callback) const {
    validate_stopping_condition(
        has_finite_stopping_limit(), budget, has_callback, stopping_parameter_label()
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
      MoveProbabilities move_probabilities = {}
  ) noexcept
      : TrajectoryMoveParams(owner_label, move_probabilities),
        num_iterations_label_(num_iterations_label),
        num_iterations_(default_num_iterations) {}
  constexpr IterationTrajectoryParams(const IterationTrajectoryParams&) noexcept = default;
  constexpr auto operator=(const IterationTrajectoryParams&) noexcept
      -> IterationTrajectoryParams& = default;
  constexpr IterationTrajectoryParams(IterationTrajectoryParams&&) noexcept = default;
  constexpr auto operator=(IterationTrajectoryParams&&) noexcept
      -> IterationTrajectoryParams& = default;
  ~IterationTrajectoryParams() = default;

private:
  std::string_view num_iterations_label_;
  std::optional<int> num_iterations_;
};

}  // namespace cetp::slots
