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

  [[nodiscard]] auto high_load_penalty_weight() const noexcept -> double {
    return high_load_penalty_weight_;
  }

  void set_high_load_penalty_weight(double high_load_penalty_weight) {
    require_finite_non_negative(high_load_penalty_weight, "Evaluation.high_load_penalty_weight");
    high_load_penalty_weight_ = high_load_penalty_weight;
  }

  [[nodiscard]] auto high_load_threshold() const noexcept -> double { return high_load_threshold_; }

  void set_high_load_threshold(double high_load_threshold) {
    require_half_open_unit_interval(high_load_threshold, "Evaluation.high_load_threshold");
    high_load_threshold_ = high_load_threshold;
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

  // Weight for the convex quadratic soft high-load penalty on each (slot, pool) whose room or seat
  // utilization exceeds `high_load_threshold_`. Set to 0.0 to disable.
  double high_load_penalty_weight_ = 0.0;

  // Utilization ratio in [0, 1) above which a (slot, pool) begins incurring soft high-load penalty.
  double high_load_threshold_ = 0.8;
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::evaluation
