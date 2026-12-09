#pragma once

#include <cmath>
#include <format>
#include <stdexcept>
#include <string_view>

#include "slots/param_validation.hpp"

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
    require_unit_interval(value, std::format("{}.guided_prob", owner_label));
    guided_prob = value;
  }
};

inline constexpr double DEFAULT_TRAJECTORY_PROB_1_MOVE = 0.7;
inline constexpr double DEFAULT_TRAJECTORY_PROB_KEMPE = 0.15;

/** Default move-operator split shared by trajectory improvers and hybrid ACO polish. */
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
  [[nodiscard]] auto guided_prob() const noexcept -> double {
    return move_probabilities_.guided_prob;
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
  void set_guided_prob(double guided_prob) {
    move_probabilities_.set_guided_prob(guided_prob, owner_label_);
  }

protected:
  constexpr TrajectoryMoveParams(std::string_view owner_label, MoveProbabilities defaults) noexcept
      : owner_label_(owner_label),
        move_probabilities_(defaults) {}

private:
  std::string_view owner_label_;
  MoveProbabilities move_probabilities_;
};

}  // namespace cetp::slots
