#pragma once

#include "utils/param_validation.hpp"

namespace cetp::evaluation {

class Params {
public:
  [[nodiscard]] auto penalty_decay_base() const noexcept -> double { return penalty_decay_base_; }

  void set_penalty_decay_base(double penalty_decay_base) {
    require_finite_greater_than(penalty_decay_base, 1.0, "Evaluation.penalty_decay_base");
    penalty_decay_base_ = penalty_decay_base;
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  // NOLINTBEGIN(*-magic-numbers)

  // Base for the exponential decay of time-gap penalties (base ^ -delta_days).
  // Controls how fast the penalty drops: 2.0 halves the penalty each day.
  double penalty_decay_base_ = 2.0;
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::evaluation
