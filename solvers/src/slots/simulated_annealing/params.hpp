#pragma once

#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>

#include "slots/move_probabilities.hpp"

namespace cetp::slots::simulated_annealing {

/** Hyperparameters controlling Simulated Annealing cooling schedule and move sampling. */
class Params {
public:
  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto initial_temp() const noexcept -> double { return initial_temp_; }
  [[nodiscard]] auto cooling_rate() const noexcept -> double { return cooling_rate_; }
  [[nodiscard]] auto min_temp() const noexcept -> double { return min_temp_; }
  [[nodiscard]] auto move_probabilities() const noexcept -> const MoveProbabilities& {
    return move_probabilities_;
  }
  [[nodiscard]] auto prob_1_move() const noexcept -> double {
    return move_probabilities_.prob_1_move;
  }
  [[nodiscard]] auto prob_kempe() const noexcept -> double {
    return move_probabilities_.prob_kempe;
  }

  void set_num_iters(std::optional<int> num_iters) {
    if (num_iters.has_value() && *num_iters < 0) {
      throw std::invalid_argument(
          std::format("SA.num_iters must be non-negative or None (got: {})", *num_iters)
      );
    }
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

  void set_cooling_rate(double cooling_rate) {
    if (!std::isfinite(cooling_rate) || cooling_rate <= 0.0 || cooling_rate >= 1.0) {
      throw std::invalid_argument(
          std::format("SA.cooling_rate must be finite and in (0, 1) (got: {})", cooling_rate)
      );
    }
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

  void set_prob_1_move(double prob_1_move) {
    move_probabilities_.set_prob_1_move(prob_1_move, "SA");
  }

  void set_prob_kempe(double prob_kempe) { move_probabilities_.set_prob_kempe(prob_kempe, "SA"); }

  void set_move_probs(double prob_1_move, double prob_kempe) {
    move_probabilities_.set_both(prob_1_move, prob_kempe, "SA");
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 10'000;  // Max SA iterations (nullopt = budget-only)
  double initial_temp_ = 100.0;            // Starting Metropolis temperature
  double cooling_rate_ = 0.999;            // Geometric factor per iteration when num_iters is set
  double min_temp_ = 1e-3;                 // Minimum temperature floor
  MoveProbabilities move_probabilities_{.prob_1_move = 0.7, .prob_kempe = 0.15};
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::simulated_annealing
