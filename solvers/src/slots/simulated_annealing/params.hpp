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
  static constexpr double DEFAULT_COOLING_RATE = 0.999;

  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto initial_temp() const noexcept -> double { return initial_temp_; }
  [[nodiscard]] auto cooling_rate() const noexcept -> std::optional<double> {
    return cooling_rate_;
  }
  [[nodiscard]] auto min_temp() const noexcept -> double { return min_temp_; }
  [[nodiscard]] auto auto_initial_temp() const noexcept -> bool { return auto_initial_temp_; }
  [[nodiscard]] auto initial_acceptance_prob() const noexcept -> double {
    return initial_acceptance_prob_;
  }
  [[nodiscard]] auto reheat_patience() const noexcept -> std::optional<int> {
    return reheat_patience_;
  }
  [[nodiscard]] auto reheat_factor() const noexcept -> double { return reheat_factor_; }
  [[nodiscard]] auto move_probabilities() const noexcept -> const MoveProbabilities& {
    return move_probabilities_;
  }
  [[nodiscard]] auto prob_1_move() const noexcept -> double {
    return move_probabilities_.prob_1_move;
  }
  [[nodiscard]] auto prob_kempe() const noexcept -> double {
    return move_probabilities_.prob_kempe;
  }
  [[nodiscard]] auto guided_prob() const noexcept -> double {
    return move_probabilities_.guided_prob;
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

  void set_cooling_rate(std::optional<double> cooling_rate) {
    if (cooling_rate.has_value()
        && (!std::isfinite(*cooling_rate) || *cooling_rate <= 0.0 || *cooling_rate >= 1.0)) {
      throw std::invalid_argument(
          std::format(
              "SA.cooling_rate must be finite and in (0, 1) or None (got: {})",
              *cooling_rate
          )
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

  void set_auto_initial_temp(bool auto_initial_temp) noexcept {
    auto_initial_temp_ = auto_initial_temp;
  }

  void set_initial_acceptance_prob(double initial_acceptance_prob) {
    if (!std::isfinite(initial_acceptance_prob) || initial_acceptance_prob <= 0.0
        || initial_acceptance_prob >= 1.0) {
      throw std::invalid_argument(
          std::format(
              "SA.initial_acceptance_prob must be finite and in (0, 1) (got: {})",
              initial_acceptance_prob
          )
      );
    }
    initial_acceptance_prob_ = initial_acceptance_prob;
  }

  void set_reheat_patience(std::optional<int> reheat_patience) {
    if (reheat_patience.has_value() && *reheat_patience <= 0) {
      throw std::invalid_argument(
          std::format("SA.reheat_patience must be positive or None (got: {})", *reheat_patience)
      );
    }
    reheat_patience_ = reheat_patience;
  }

  void set_reheat_factor(double reheat_factor) {
    if (!std::isfinite(reheat_factor) || reheat_factor <= 0.0 || reheat_factor > 1.0) {
      throw std::invalid_argument(
          std::format("SA.reheat_factor must be finite and in (0, 1] (got: {})", reheat_factor)
      );
    }
    reheat_factor_ = reheat_factor;
  }

  void set_prob_1_move(double prob_1_move) {
    move_probabilities_.set_prob_1_move(prob_1_move, "SA");
  }

  void set_prob_kempe(double prob_kempe) { move_probabilities_.set_prob_kempe(prob_kempe, "SA"); }

  void set_move_probs(double prob_1_move, double prob_kempe) {
    move_probabilities_.set_both(prob_1_move, prob_kempe, "SA");
  }

  void set_guided_prob(double guided_prob) {
    move_probabilities_.set_guided_prob(guided_prob, "SA");
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 10'000;  // Max SA iterations (nullopt = budget-only)
  double initial_temp_ = 100.0;            // Starting Metropolis temperature
  std::optional<double> cooling_rate_ = DEFAULT_COOLING_RATE;  // Geometric factor (nullopt = auto)
  double min_temp_ = 1e-3;                                     // Minimum temperature floor
  bool auto_initial_temp_ = false;        // Calibrate initial_temp from positive deltas
  double initial_acceptance_prob_ = 0.8;  // Target acceptance prob for auto_initial_temp
  std::optional<int> reheat_patience_;    // Non-improving steps before reheat (nullopt = off)
  double reheat_factor_ = 0.5;            // Fraction of initial_temp restored on reheat
  MoveProbabilities move_probabilities_{.prob_1_move = 0.7, .prob_kempe = 0.15};
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::simulated_annealing
