#pragma once

#include <optional>

#include "slots/move_probabilities.hpp"
#include "slots/param_validation.hpp"

namespace cetp::slots::late_acceptance {

/** Hyperparameters controlling Late Acceptance Hill Climbing fitness history and sampling. */
class Params : public TrajectoryMoveParams {
public:
  // NOLINTNEXTLINE(*-magic-numbers)
  Params() noexcept : TrajectoryMoveParams("LAHC", {.prob_1_move = 0.7, .prob_kempe = 0.15}) {}

  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto history_length() const noexcept -> int { return history_length_; }
  [[nodiscard]] auto restart_patience() const noexcept -> std::optional<int> {
    return restart_patience_;
  }

  void set_num_iters(std::optional<int> num_iters) {
    require_optional_non_negative(num_iters, "LAHC.num_iters");
    num_iters_ = num_iters;
  }

  void set_history_length(int history_length) {
    require_positive(history_length, "LAHC.history_length");
    history_length_ = history_length;
  }

  void set_restart_patience(std::optional<int> restart_patience) {
    require_optional_positive(restart_patience, "LAHC.restart_patience");
    restart_patience_ = restart_patience;
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 10'000;  // Max LAHC iterations (nullopt = budget-only)
  int history_length_ = 50;                // Circular fitness comparison buffer length
  std::optional<int> restart_patience_;    // Non-improving steps before restart/perturbation
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::late_acceptance
