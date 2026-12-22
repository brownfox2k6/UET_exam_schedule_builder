#pragma once

#include "slots/trajectory/common/iteration_trajectory_params.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::late_acceptance {

/** Hyperparameters controlling Late Acceptance Hill Climbing fitness history and sampling. */
class Params : public IterationTrajectoryParams {
public:
  Params() noexcept
      : IterationTrajectoryParams("LAHC", DEFAULT_NUM_ITERATIONS, "LAHC.num_iterations") {}

  [[nodiscard]] auto history_length() const noexcept -> int { return history_length_; }

  void set_history_length(int history_length) {
    require_positive(history_length, "LAHC.history_length");
    history_length_ = history_length;
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  // NOLINTBEGIN(*-magic-numbers)
  static constexpr int DEFAULT_NUM_ITERATIONS = 10'000;  // Max LAHC iterations (nullopt = budget)
  int history_length_ = 5'000;  // Circular fitness comparison buffer length
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::late_acceptance
