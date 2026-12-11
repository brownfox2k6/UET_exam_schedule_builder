#pragma once

#include <optional>

#include "utils/param_validation.hpp"

namespace cetp::evaluation {

class Params {
public:
  [[nodiscard]] auto penalty_decay_base() const noexcept -> double { return penalty_decay_base_; }

  void set_penalty_decay_base(double penalty_decay_base) {
    require_finite_greater_than(penalty_decay_base, 1.0, "Evaluation.penalty_decay_base");
    penalty_decay_base_ = penalty_decay_base;
  }

  [[nodiscard]] auto max_penalty_days() const noexcept -> std::optional<double> {
    return max_penalty_days_;
  }

  void set_max_penalty_days(std::optional<double> max_penalty_days) {
    require_optional_finite_positive(max_penalty_days, "Evaluation.max_penalty_days");
    max_penalty_days_ = max_penalty_days;
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  // NOLINTBEGIN(*-magic-numbers)

  // Base for the exponential decay of time-gap penalties (base ^ -delta_days).
  // Controls how fast the penalty drops: 2.0 halves the penalty each day.
  double penalty_decay_base_ = 2.0;

  // Optional cutoff window (in days) beyond which proximity penalty drops smoothly to zero:
  // base ^ (-delta_days) - base ^ (-max_penalty_days) for delta_days < max_penalty_days, else 0.
  // When std::nullopt, unbounded exponential decay is used.
  std::optional<double> max_penalty_days_ = std::nullopt;
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::evaluation
