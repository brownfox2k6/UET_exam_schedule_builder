#pragma once

#include <cmath>
#include <string_view>

#include "utils/exception.hpp"

namespace cetp::slots {

/** Validated simplex weights for 1-move, Kempe-chain swap, and fallback 2-swap sampling. */
struct MoveProbabilities {
  // NOLINTBEGIN(*-non-private-*)
  double prob_1_move = 0.0;
  double prob_kempe = 0.0;
  // NOLINTEND(*-non-private-*)

  void set_prob_1_move(double value, std::string_view owner_label) {
    if (!std::isfinite(value) || value < 0.0 || value > 1.0 || (value + prob_kempe) > 1.0) {
      throw invalid_argument(
          "{}.prob_1_move must be finite, in [0, 1], and satisfy "
          "prob_1_move + prob_kempe <= 1.0 (got: {}, prob_kempe: {})",
          owner_label,
          value,
          prob_kempe
      );
    }
    prob_1_move = value;
  }

  void set_prob_kempe(double value, std::string_view owner_label) {
    if (!std::isfinite(value) || value < 0.0 || value > 1.0 || (prob_1_move + value) > 1.0) {
      throw invalid_argument(
          "{}.prob_kempe must be finite, in [0, 1], and satisfy "
          "prob_1_move + prob_kempe <= 1.0 (got: {}, prob_1_move: {})",
          owner_label,
          value,
          prob_1_move
      );
    }
    prob_kempe = value;
  }

  void set_both(double new_prob_1_move, double new_prob_kempe, std::string_view owner_label) {
    if (!std::isfinite(new_prob_1_move) || !std::isfinite(new_prob_kempe) || new_prob_1_move < 0.0
        || new_prob_kempe < 0.0 || (new_prob_1_move + new_prob_kempe) > 1.0) {
      throw invalid_argument(
          "{} move probabilities must be finite, non-negative, and sum to <= 1.0 "
          "(got prob_1_move={}, prob_kempe={})",
          owner_label,
          new_prob_1_move,
          new_prob_kempe
      );
    }
    prob_1_move = new_prob_1_move;
    prob_kempe = new_prob_kempe;
  }

  friend auto operator==(const MoveProbabilities&, const MoveProbabilities&) noexcept
      -> bool = default;
};

inline constexpr double DEFAULT_TRAJECTORY_PROB_1_MOVE = 0.7;
inline constexpr double DEFAULT_TRAJECTORY_PROB_KEMPE = 0.15;

/** Default move-operator split shared by trajectory improvers. */
inline constexpr MoveProbabilities DEFAULT_TRAJECTORY_MOVE_PROBABILITIES{
    .prob_1_move = DEFAULT_TRAJECTORY_PROB_1_MOVE,
    .prob_kempe = DEFAULT_TRAJECTORY_PROB_KEMPE,
};

/** Non-polymorphic mixin for validated `MoveProbabilities` accessors in trajectory params. */
class TrajectoryMoveParams {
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

  void set_prob_1_move(double prob_1_move) {
    move_probabilities_.set_prob_1_move(prob_1_move, owner_label_);
  }
  void set_prob_kempe(double prob_kempe) {
    move_probabilities_.set_prob_kempe(prob_kempe, owner_label_);
  }
  void set_move_probs(double prob_1_move, double prob_kempe) {
    move_probabilities_.set_both(prob_1_move, prob_kempe, owner_label_);
  }

  friend auto operator==(const TrajectoryMoveParams&, const TrajectoryMoveParams&) noexcept
      -> bool = default;

protected:
  constexpr TrajectoryMoveParams(std::string_view owner_label, MoveProbabilities defaults) noexcept
      : owner_label_(owner_label),
        move_probabilities_(defaults) {}

private:
  std::string_view owner_label_;
  MoveProbabilities move_probabilities_;
};

}  // namespace cetp::slots
