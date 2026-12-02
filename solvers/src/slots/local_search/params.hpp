#pragma once

#include <cmath>
#include <format>
#include <stdexcept>

namespace cetp::slots::local_search {

class Params {
public:
  [[nodiscard]] auto prob_1_move() const noexcept -> double { return prob_1_move_; }
  [[nodiscard]] auto prob_kempe() const noexcept -> double { return prob_kempe_; }
  [[nodiscard]] auto max_improvements() const noexcept -> int { return max_improvements_; }
  [[nodiscard]] auto patience() const noexcept -> int { return patience_; }

  void set_prob_1_move(double prob_1_move) {
    if (!std::isfinite(prob_1_move) || prob_1_move < 0.0 || prob_1_move > 1.0
        || (prob_1_move + prob_kempe_) > 1.0) {
      throw std::invalid_argument(
          std::format(
              "LS.prob_1_move must be finite, in [0, 1], and satisfy prob_1_move + prob_kempe <= 1.0 "
              "(got: {}, prob_kempe: {})",
              prob_1_move,
              prob_kempe_
          )
      );
    }
    prob_1_move_ = prob_1_move;
  }

  void set_prob_kempe(double prob_kempe) {
    if (!std::isfinite(prob_kempe) || prob_kempe < 0.0 || prob_kempe > 1.0
        || (prob_1_move_ + prob_kempe) > 1.0) {
      throw std::invalid_argument(
          std::format(
              "LS.prob_kempe must be finite, in [0, 1], and satisfy prob_1_move + prob_kempe <= 1.0 "
              "(got: {}, prob_1_move: {})",
              prob_kempe,
              prob_1_move_
          )
      );
    }
    prob_kempe_ = prob_kempe;
  }

  void set_move_probs(double prob_1_move, double prob_kempe) {
    if (!std::isfinite(prob_1_move) || !std::isfinite(prob_kempe) || prob_1_move < 0.0
        || prob_kempe < 0.0 || (prob_1_move + prob_kempe) > 1.0) {
      throw std::invalid_argument(
          std::format(
              "LS move probabilities must be finite, non-negative, and sum to <= 1.0 "
              "(got prob_1_move={}, prob_kempe={})",
              prob_1_move,
              prob_kempe
          )
      );
    }
    prob_1_move_ = prob_1_move;
    prob_kempe_ = prob_kempe;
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
  double prob_1_move_ = 0.5;   // Probability of applying 1-move operator
  double prob_kempe_ = 0.0;    // Probability of applying Kempe-chain swap (remainder = 2-swap)
  int max_improvements_ = 10;  // Maximum number of actual successful moves (downhill steps)
  int patience_ = 100;         // Stop early after this many consecutive non-improving attempts
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::local_search
