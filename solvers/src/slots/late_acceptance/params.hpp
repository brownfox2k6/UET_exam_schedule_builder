#pragma once

#include <format>
#include <optional>
#include <stdexcept>

#include "slots/move_probabilities.hpp"

namespace cetp::slots::late_acceptance {

/** Hyperparameters controlling Late Acceptance Hill Climbing fitness history and sampling. */
class Params {
public:
  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto history_length() const noexcept -> int { return history_length_; }
  [[nodiscard]] auto restart_patience() const noexcept -> std::optional<int> {
    return restart_patience_;
  }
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
          std::format("LAHC.num_iters must be non-negative or None (got: {})", *num_iters)
      );
    }
    num_iters_ = num_iters;
  }

  void set_history_length(int history_length) {
    if (history_length <= 0) {
      throw std::invalid_argument(
          std::format("LAHC.history_length must be positive (got: {})", history_length)
      );
    }
    history_length_ = history_length;
  }

  void set_restart_patience(std::optional<int> restart_patience) {
    if (restart_patience.has_value() && *restart_patience <= 0) {
      throw std::invalid_argument(
          std::format("LAHC.restart_patience must be positive or None (got: {})", *restart_patience)
      );
    }
    restart_patience_ = restart_patience;
  }

  void set_prob_1_move(double prob_1_move) {
    move_probabilities_.set_prob_1_move(prob_1_move, "LAHC");
  }

  void set_prob_kempe(double prob_kempe) { move_probabilities_.set_prob_kempe(prob_kempe, "LAHC"); }

  void set_move_probs(double prob_1_move, double prob_kempe) {
    move_probabilities_.set_both(prob_1_move, prob_kempe, "LAHC");
  }

  void set_guided_prob(double guided_prob) {
    move_probabilities_.set_guided_prob(guided_prob, "LAHC");
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 10'000;  // Max LAHC iterations (nullopt = budget-only)
  int history_length_ = 50;                // Circular fitness comparison buffer length
  std::optional<int> restart_patience_;    // Non-improving steps before restart/perturbation
  MoveProbabilities move_probabilities_{.prob_1_move = 0.7, .prob_kempe = 0.15};
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::late_acceptance
