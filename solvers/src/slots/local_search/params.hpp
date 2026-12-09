#pragma once

#include <optional>

#include "slots/move_probabilities.hpp"
#include "slots/param_validation.hpp"

namespace cetp::slots::local_search {

class Params : public TrajectoryMoveParams {
public:
  // NOLINTNEXTLINE(*-magic-numbers)
  Params() noexcept : TrajectoryMoveParams("LS", {.prob_1_move = 0.5, .prob_kempe = 0.0}) {}

  [[nodiscard]] auto max_improvements() const noexcept -> std::optional<int> {
    return max_improvements_;
  }
  [[nodiscard]] auto patience() const noexcept -> std::optional<int> { return patience_; }
  [[nodiscard]] auto systematic() const noexcept -> bool { return systematic_; }

  void set_max_improvements(std::optional<int> max_improvements) {
    require_optional_non_negative(max_improvements, "LS.max_improvements");
    max_improvements_ = max_improvements;
  }

  void set_patience(std::optional<int> patience) {
    require_optional_non_negative(patience, "LS.patience");
    patience_ = patience;
  }

  void set_systematic(bool systematic) noexcept { systematic_ = systematic; }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> max_improvements_ = 10;  // Max successful downhill moves (nullopt = unbounded)
  std::optional<int> patience_ = 100;         // Max non-improving stochastic steps
  bool systematic_ = false;                   // Full shuffled first-improvement passes vs. sampling
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::local_search
