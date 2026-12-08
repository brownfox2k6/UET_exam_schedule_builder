#pragma once

#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>

#include "slots/move_probabilities.hpp"

namespace cetp::slots::great_deluge {

/** Hyperparameters controlling Great Deluge and Flex-Deluge acceptance boundaries. */
class Params {
public:
  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto initial_level_factor() const noexcept -> double {
    return initial_level_factor_;
  }
  [[nodiscard]] auto final_level_factor() const noexcept -> double { return final_level_factor_; }
  [[nodiscard]] auto flexibility() const noexcept -> double { return flexibility_; }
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
          std::format("GD.num_iters must be non-negative or None (got: {})", *num_iters)
      );
    }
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
    if (!std::isfinite(final_level_factor) || final_level_factor < 0.0
        || final_level_factor > 1.0) {
      throw std::invalid_argument(
          std::format(
              "GD.final_level_factor must be finite and in [0, 1] (got: {})",
              final_level_factor
          )
      );
    }
    final_level_factor_ = final_level_factor;
  }

  void set_flexibility(double flexibility) {
    if (!std::isfinite(flexibility) || flexibility < 0.0 || flexibility > 1.0) {
      throw std::invalid_argument(
          std::format("GD.flexibility must be finite and in [0, 1] (got: {})", flexibility)
      );
    }
    flexibility_ = flexibility;
  }

  void set_prob_1_move(double prob_1_move) {
    move_probabilities_.set_prob_1_move(prob_1_move, "GD");
  }

  void set_prob_kempe(double prob_kempe) { move_probabilities_.set_prob_kempe(prob_kempe, "GD"); }

  void set_move_probs(double prob_1_move, double prob_kempe) {
    move_probabilities_.set_both(prob_1_move, prob_kempe, "GD");
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 10'000;  // Max GD/Flex-Deluge iterations (nullopt = budget-only)
  double initial_level_factor_ = 1.05;     // Initial water level multiplier over initial penalty
  double final_level_factor_ = 0.0;        // Final water level multiplier over initial penalty
  double flexibility_ = 0.0;               // Burke & Bykov flexibility (0 = classical GD)
  MoveProbabilities move_probabilities_{.prob_1_move = 0.7, .prob_kempe = 0.15};
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::great_deluge
