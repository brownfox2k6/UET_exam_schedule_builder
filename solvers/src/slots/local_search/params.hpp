#pragma once

#include <format>
#include <optional>
#include <stdexcept>

#include "slots/move_probabilities.hpp"

namespace cetp::slots::local_search {

class Params {
public:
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
  [[nodiscard]] auto max_improvements() const noexcept -> std::optional<int> {
    return max_improvements_;
  }
  [[nodiscard]] auto patience() const noexcept -> std::optional<int> { return patience_; }
  [[nodiscard]] auto systematic() const noexcept -> bool { return systematic_; }

  void set_prob_1_move(double prob_1_move) {
    move_probabilities_.set_prob_1_move(prob_1_move, "LS");
  }

  void set_prob_kempe(double prob_kempe) { move_probabilities_.set_prob_kempe(prob_kempe, "LS"); }

  void set_move_probs(double prob_1_move, double prob_kempe) {
    move_probabilities_.set_both(prob_1_move, prob_kempe, "LS");
  }

  void set_guided_prob(double guided_prob) {
    move_probabilities_.set_guided_prob(guided_prob, "LS");
  }

  void set_max_improvements(std::optional<int> max_improvements) {
    if (max_improvements.has_value() && *max_improvements < 0) {
      throw std::invalid_argument(
          std::format(
              "LS.max_improvements must be non-negative or None (got: {})",
              *max_improvements
          )
      );
    }
    max_improvements_ = max_improvements;
  }

  void set_patience(std::optional<int> patience) {
    if (patience.has_value() && *patience < 0) {
      throw std::invalid_argument(
          std::format("LS.patience must be non-negative or None (got: {})", *patience)
      );
    }
    patience_ = patience;
  }

  void set_systematic(bool systematic) noexcept { systematic_ = systematic; }

private:
  // NOLINTBEGIN(*-magic-numbers)
  MoveProbabilities move_probabilities_{.prob_1_move = 0.5, .prob_kempe = 0.0};
  std::optional<int> max_improvements_ = 10;  // Max successful downhill moves (nullopt = unbounded)
  std::optional<int> patience_ = 100;         // Max non-improving steps (nullopt = budget-only)
  bool systematic_ = false;                   // Full shuffled first-improvement passes vs. sampling
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::local_search
