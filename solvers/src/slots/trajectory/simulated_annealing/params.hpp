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

  [[nodiscard]] auto initial_temperature() const noexcept -> double { return initial_temperature_; }
  [[nodiscard]] auto cooling_rate() const noexcept -> std::optional<double> {
    return cooling_rate_;
  }
  [[nodiscard]] auto min_temperature() const noexcept -> double { return min_temperature_; }

  void set_initial_temperature(double initial_temperature) {
    set_temperature_bounds(min_temperature_, initial_temperature);
  }

  void set_cooling_rate(std::optional<double> cooling_rate) {
    require_optional_open_unit_interval(cooling_rate, "SA.cooling_rate");
    cooling_rate_ = cooling_rate;
  }

  void set_min_temperature(double min_temperature) {
    set_temperature_bounds(min_temperature, initial_temperature_);
  }

  void set_temperature_bounds(double min_temperature, double initial_temperature) {
    require_positive_bounds(min_temperature, initial_temperature, TEMPERATURE_BOUNDS);
    min_temperature_ = min_temperature;
    initial_temperature_ = initial_temperature;
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  static constexpr BoundsConstraint TEMPERATURE_BOUNDS{
      .owner_label = "SA",
      .lower_name = "min_temperature",
      .upper_name = "initial_temperature",
      .is_strict_upper = false,
  };

  static constexpr int DEFAULT_NUM_ITERATIONS =
      10'000;                           // Max SA iterations (nullopt = budget-only)
  double initial_temperature_ = 100.0;  // Starting Metropolis temperature
  std::optional<double> cooling_rate_ = DEFAULT_COOLING_RATE;  // Geometric factor (nullopt = auto)
  double min_temperature_ = 1e-3;                              // Minimum temperature floor
};

}  // namespace cetp::slots::simulated_annealing
