#pragma once

#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>

#include "slots/move_probabilities.hpp"
#include "slots/param_validation.hpp"

namespace cetp::slots::great_deluge {

/** Hyperparameters controlling Great Deluge and Flex-Deluge acceptance boundaries. */
class Params : public TrajectoryMoveParams {
public:
  // NOLINTNEXTLINE(*-magic-numbers)
  Params() noexcept : TrajectoryMoveParams("GD", {.prob_1_move = 0.7, .prob_kempe = 0.15}) {}

  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto initial_level_factor() const noexcept -> double {
    return initial_level_factor_;
  }
  [[nodiscard]] auto final_level_factor() const noexcept -> double { return final_level_factor_; }
  [[nodiscard]] auto flexibility() const noexcept -> double { return flexibility_; }
  [[nodiscard]] auto decay_exponent() const noexcept -> double { return decay_exponent_; }
  [[nodiscard]] auto reheat_patience() const noexcept -> std::optional<int> {
    return reheat_patience_;
  }

  void set_num_iters(std::optional<int> num_iters) {
    require_optional_non_negative(num_iters, "GD.num_iters");
    num_iters_ = num_iters;
  }

  void set_initial_level_factor(double initial_level_factor) {
    if (!std::isfinite(initial_level_factor) || initial_level_factor < 1.0) {
      throw std::invalid_argument(
          std::format(
              "GD.initial_level_factor must be finite and >= 1.0 (got: {})",
              initial_level_factor
          )
      );
    }
    initial_level_factor_ = initial_level_factor;
  }

  void set_final_level_factor(double final_level_factor) {
    require_unit_interval(final_level_factor, "GD.final_level_factor");
    final_level_factor_ = final_level_factor;
  }

  void set_flexibility(double flexibility) {
    require_unit_interval(flexibility, "GD.flexibility");
    flexibility_ = flexibility;
  }

  void set_decay_exponent(double decay_exponent) {
    require_finite_positive(decay_exponent, "GD.decay_exponent");
    decay_exponent_ = decay_exponent;
  }

  void set_reheat_patience(std::optional<int> reheat_patience) {
    require_optional_positive(reheat_patience, "GD.reheat_patience");
    reheat_patience_ = reheat_patience;
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 10'000;  // Max GD/Flex-Deluge iterations (nullopt = budget-only)
  double initial_level_factor_ = 1.05;     // Initial water level multiplier over initial penalty
  double final_level_factor_ = 0.0;        // Final water level multiplier over initial penalty
  double flexibility_ = 0.0;               // Burke & Bykov flexibility (0 = classical GD)
  double decay_exponent_ = 1.0;            // Water-level decay curve exponent (1.0 = linear)
  std::optional<int> reheat_patience_;     // Non-improving steps before water-level reheat
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::great_deluge
