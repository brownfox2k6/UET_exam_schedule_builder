#pragma once

#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>

#include "slots/move_probabilities.hpp"
#include "slots/param_validation.hpp"

namespace cetp::slots::simulated_annealing {

/** Hyperparameters controlling Simulated Annealing cooling schedule and move sampling. */
class Params : public TrajectoryMoveParams {
public:
  static constexpr double DEFAULT_COOLING_RATE = 0.999;

  Params() noexcept
      : TrajectoryMoveParams("SA", DEFAULT_TRAJECTORY_MOVE_PROBABILITIES) {}

  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto initial_temp() const noexcept -> double { return initial_temp_; }
  [[nodiscard]] auto cooling_rate() const noexcept -> std::optional<double> {
    return cooling_rate_;
  }
  [[nodiscard]] auto min_temp() const noexcept -> double { return min_temp_; }

  void set_num_iters(std::optional<int> num_iters) {
    require_optional_non_negative(num_iters, "SA.num_iters");
    num_iters_ = num_iters;
  }

  void set_initial_temp(double initial_temp) {
    if (!std::isfinite(initial_temp) || initial_temp <= 0.0 || initial_temp < min_temp_) {
      throw std::invalid_argument(
          std::format(
              "SA.initial_temp must be finite, positive, and >= min_temp (got: {}, min_temp: {})",
              initial_temp,
              min_temp_
          )
      );
    }
    initial_temp_ = initial_temp;
  }

  void set_cooling_rate(std::optional<double> cooling_rate) {
    require_optional_open_unit_interval(cooling_rate, "SA.cooling_rate");
    cooling_rate_ = cooling_rate;
  }

  void set_min_temp(double min_temp) {
    if (!std::isfinite(min_temp) || min_temp <= 0.0 || min_temp > initial_temp_) {
      throw std::invalid_argument(
          std::format(
              "SA.min_temp must be finite, positive, and <= initial_temp "
              "(got: {}, initial_temp: {})",
              min_temp,
              initial_temp_
          )
      );
    }
    min_temp_ = min_temp;
  }

  void set_temp_bounds(double min_temp, double initial_temp) {
    if (!std::isfinite(min_temp) || !std::isfinite(initial_temp) || min_temp <= 0.0
        || min_temp > initial_temp) {
      throw std::invalid_argument(
          std::format(
              "SA temperature bounds must satisfy 0 < min_temp <= initial_temp (got: {}, {})",
              min_temp,
              initial_temp
          )
      );
    }
    min_temp_ = min_temp;
    initial_temp_ = initial_temp;
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 10'000;  // Max SA iterations (nullopt = budget-only)
  double initial_temp_ = 100.0;            // Starting Metropolis temperature
  std::optional<double> cooling_rate_ = DEFAULT_COOLING_RATE;  // Geometric factor (nullopt = auto)
  double min_temp_ = 1e-3;                                     // Minimum temperature floor
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::simulated_annealing
