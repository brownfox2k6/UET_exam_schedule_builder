#pragma once

#include <format>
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
  [[nodiscard]] auto max_improvements() const noexcept -> int { return max_improvements_; }
  [[nodiscard]] auto patience() const noexcept -> int { return patience_; }

  void set_prob_1_move(double prob_1_move) {
    move_probabilities_.set_prob_1_move(prob_1_move, "LS");
  }

  void set_prob_kempe(double prob_kempe) { move_probabilities_.set_prob_kempe(prob_kempe, "LS"); }

  void set_move_probs(double prob_1_move, double prob_kempe) {
    move_probabilities_.set_both(prob_1_move, prob_kempe, "LS");
  }

  void set_max_improvements(int max_improvements) {
    if (max_improvements < 0) {
      throw std::invalid_argument(
          std::format("LS.max_improvements must be non-negative (got: {})", max_improvements)
      );
    }
    max_improvements_ = max_improvements;
  }

  void set_patience(int patience) {
    if (patience < 0) {
      throw std::invalid_argument(
          std::format("LS.patience must be non-negative (got: {})", patience)
      );
    }
    patience_ = patience;
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  MoveProbabilities move_probabilities_{.prob_1_move = 0.5, .prob_kempe = 0.0};
  int max_improvements_ = 10;  // Maximum number of actual successful moves (downhill steps)
  int patience_ = 100;         // Stop early after this many consecutive non-improving attempts
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::local_search
