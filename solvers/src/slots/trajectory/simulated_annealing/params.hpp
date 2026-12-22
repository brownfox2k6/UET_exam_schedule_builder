#pragma once

#include <optional>

#include "slots/trajectory/common/iteration_trajectory_params.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::simulated_annealing {

/** Hyperparameters controlling Simulated Annealing cooling schedule and move sampling. */
class Params : public IterationTrajectoryParams {
public:
  static constexpr double DEFAULT_COOLING_RATE = 0.999;

  Params() noexcept
      : IterationTrajectoryParams("SA", DEFAULT_NUM_ITERATIONS, "SA.num_iterations") {}

  [[nodiscard]] auto initial_temp() const noexcept -> double { return initial_temp_; }
  [[nodiscard]] auto cooling_rate() const noexcept -> std::optional<double> {
    return cooling_rate_;
  }
  [[nodiscard]] auto min_temp() const noexcept -> double { return min_temp_; }

  void set_initial_temp(double initial_temp) { set_temp_bounds(min_temp_, initial_temp); }

  void set_cooling_rate(std::optional<double> cooling_rate) {
    require_optional_open_unit_interval(cooling_rate, "SA.cooling_rate");
    cooling_rate_ = cooling_rate;
  }

  void set_min_temp(double min_temp) { set_temp_bounds(min_temp, initial_temp_); }

  void set_temp_bounds(double min_temp, double initial_temp) {
    require_positive_bounds(min_temp, initial_temp, TEMP_BOUNDS);
    min_temp_ = min_temp;
    initial_temp_ = initial_temp;
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  static constexpr BoundsConstraint TEMP_BOUNDS{
      .owner_label = "SA",
      .lower_name = "min_temp",
      .upper_name = "initial_temp",
      .strict_upper = false,
  };

  // NOLINTBEGIN(*-magic-numbers)
  static constexpr int DEFAULT_NUM_ITERATIONS =
      10'000;                    // Max SA iterations (nullopt = budget-only)
  double initial_temp_ = 100.0;  // Starting Metropolis temperature
  std::optional<double> cooling_rate_ = DEFAULT_COOLING_RATE;  // Geometric factor (nullopt = auto)
  double min_temp_ = 1e-3;                                     // Minimum temperature floor
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::simulated_annealing
