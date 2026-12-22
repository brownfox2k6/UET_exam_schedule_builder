#pragma once

#include "slots/trajectory/common/iteration_trajectory_params.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::great_deluge {

/** Hyperparameters controlling Great Deluge acceptance boundary and move sampling. */
class Params : public IterationTrajectoryParams {
public:
  Params() noexcept
      : IterationTrajectoryParams("GD", DEFAULT_NUM_ITERATIONS, "GD.num_iterations") {}

  [[nodiscard]] auto initial_level_factor() const noexcept -> double {
    return initial_level_factor_;
  }

  void set_initial_level_factor(double initial_level_factor) {
    require_finite_at_least(initial_level_factor, 1.0, "GD.initial_level_factor");
    initial_level_factor_ = initial_level_factor;
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  // NOLINTBEGIN(*-magic-numbers)
  static constexpr int DEFAULT_NUM_ITERATIONS = 10'000;  // Max GD iterations (nullopt = budget)
  double initial_level_factor_ = 1.05;  // Initial water level multiplier over initial penalty
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::great_deluge
