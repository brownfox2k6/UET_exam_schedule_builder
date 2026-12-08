#pragma once

#include <cmath>
#include <format>
#include <stdexcept>
#include <string_view>

namespace cetp::slots {

/** Validated simplex weights for 1-move, Kempe-chain swap, fallback 2-swap, and guided sampling. */
struct MoveProbabilities {
  // NOLINTBEGIN(*-non-private-*)
  double prob_1_move = 0.0;
  double prob_kempe = 0.0;
  double guided_prob = 0.0;
  // NOLINTEND(*-non-private-*)

  void set_prob_1_move(double value, std::string_view owner_label) {
    if (!std::isfinite(value) || value < 0.0 || value > 1.0 || (value + prob_kempe) > 1.0) {
      throw std::invalid_argument(
          std::format(
              "{}.prob_1_move must be finite, in [0, 1], and satisfy "
              "prob_1_move + prob_kempe <= 1.0 (got: {}, prob_kempe: {})",
              owner_label,
              value,
              prob_kempe
          )
      );
    }
    prob_1_move = value;
  }

  void set_prob_kempe(double value, std::string_view owner_label) {
    if (!std::isfinite(value) || value < 0.0 || value > 1.0 || (prob_1_move + value) > 1.0) {
      throw std::invalid_argument(
          std::format(
              "{}.prob_kempe must be finite, in [0, 1], and satisfy "
              "prob_1_move + prob_kempe <= 1.0 (got: {}, prob_1_move: {})",
              owner_label,
              value,
              prob_1_move
          )
      );
    }
    prob_kempe = value;
  }

  void set_both(double new_prob_1_move, double new_prob_kempe, std::string_view owner_label) {
    if (!std::isfinite(new_prob_1_move) || !std::isfinite(new_prob_kempe) || new_prob_1_move < 0.0
        || new_prob_kempe < 0.0 || (new_prob_1_move + new_prob_kempe) > 1.0) {
      throw std::invalid_argument(
          std::format(
              "{} move probabilities must be finite, non-negative, and sum to <= 1.0 "
              "(got prob_1_move={}, prob_kempe={})",
              owner_label,
              new_prob_1_move,
              new_prob_kempe
          )
      );
    }
    prob_1_move = new_prob_1_move;
    prob_kempe = new_prob_kempe;
  }

  void set_guided_prob(double value, std::string_view owner_label) {
    if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
      throw std::invalid_argument(
          std::format("{}.guided_prob must be finite and in [0, 1] (got: {})", owner_label, value)
      );
    }
    guided_prob = value;
  }
};

}  // namespace cetp::slots
