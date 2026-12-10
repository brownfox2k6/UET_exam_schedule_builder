#pragma once

#include <optional>

#include "slots/core/move_probabilities.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::late_acceptance {

/** Hyperparameters controlling Late Acceptance Hill Climbing fitness history and sampling. */
class Params : public TrajectoryMoveParams {
public:
  Params() noexcept
      : TrajectoryMoveParams("LAHC", DEFAULT_TRAJECTORY_MOVE_PROBABILITIES) {}

  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto history_length() const noexcept -> int { return history_length_; }

  void set_num_iters(std::optional<int> num_iters) {
    require_optional_non_negative(num_iters, "LAHC.num_iters");
    num_iters_ = num_iters;
  }

  void set_history_length(int history_length) {
    require_positive(history_length, "LAHC.history_length");
    history_length_ = history_length;
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 10'000;  // Max LAHC iterations (nullopt = budget-only)
  int history_length_ = 50;                // Circular fitness comparison buffer length
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::late_acceptance
