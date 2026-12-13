#pragma once

#include <cmath>
#include <string_view>

#include "utils/exception.hpp"

namespace cetp::slots {

/** Normalized simplex weights for 1-move, 2-swap, and Kempe-chain neighborhood sampling. */
struct MoveProbabilities {
  // NOLINTBEGIN(*-non-private-*)
  double weight_1_move = 0.0;
  double weight_2_swap = 0.0;
  double weight_kempe = 0.0;
  // NOLINTEND(*-non-private-*)

  void set(MoveProbabilities candidate, std::string_view owner_label) {
    if (!std::isfinite(candidate.weight_1_move) || !std::isfinite(candidate.weight_2_swap)
        || !std::isfinite(candidate.weight_kempe) || candidate.weight_1_move < 0.0
        || candidate.weight_2_swap < 0.0 || candidate.weight_kempe < 0.0) {
      throw invalid_argument(
          "{} move weights must be finite and non-negative "
          "(got weight_1_move={}, weight_2_swap={}, weight_kempe={})",
          owner_label,
          candidate.weight_1_move,
          candidate.weight_2_swap,
          candidate.weight_kempe
      );
    }
    const double total = candidate.weight_1_move + candidate.weight_2_swap + candidate.weight_kempe;
    if (!std::isfinite(total) || total <= 0.0) {
      throw invalid_argument(
          "{} move weights must have a finite positive sum "
          "(got weight_1_move={}, weight_2_swap={}, weight_kempe={})",
          owner_label,
          candidate.weight_1_move,
          candidate.weight_2_swap,
          candidate.weight_kempe
      );
    }
    weight_1_move = candidate.weight_1_move / total;
    weight_2_swap = candidate.weight_2_swap / total;
    weight_kempe = candidate.weight_kempe / total;
  }

  friend auto operator==(const MoveProbabilities&, const MoveProbabilities&) noexcept
      -> bool = default;
};

inline constexpr double DEFAULT_TRAJECTORY_WEIGHT_1_MOVE = 0.7;
inline constexpr double DEFAULT_TRAJECTORY_WEIGHT_2_SWAP = 0.15;
inline constexpr double DEFAULT_TRAJECTORY_WEIGHT_KEMPE = 0.15;

/** Default normalized move-operator weights shared by trajectory improvers. */
inline constexpr MoveProbabilities DEFAULT_TRAJECTORY_MOVE_PROBABILITIES{
    .weight_1_move = DEFAULT_TRAJECTORY_WEIGHT_1_MOVE,
    .weight_2_swap = DEFAULT_TRAJECTORY_WEIGHT_2_SWAP,
    .weight_kempe = DEFAULT_TRAJECTORY_WEIGHT_KEMPE,
};

/** Non-polymorphic mixin for validated, normalized `MoveProbabilities` accessors. */
class TrajectoryMoveParams {
public:
  [[nodiscard]] auto move_probabilities() const noexcept -> const MoveProbabilities& {
    return move_probabilities_;
  }
  [[nodiscard]] auto weight_1_move() const noexcept -> double {
    return move_probabilities_.weight_1_move;
  }
  [[nodiscard]] auto weight_2_swap() const noexcept -> double {
    return move_probabilities_.weight_2_swap;
  }
  [[nodiscard]] auto weight_kempe() const noexcept -> double {
    return move_probabilities_.weight_kempe;
  }

  void set_weight_1_move(double weight_1_move) {
    move_probabilities_.set(
        {
            .weight_1_move = weight_1_move,
            .weight_2_swap = move_probabilities_.weight_2_swap,
            .weight_kempe = move_probabilities_.weight_kempe,
        },
        owner_label_
    );
  }
  void set_weight_2_swap(double weight_2_swap) {
    move_probabilities_.set(
        {
            .weight_1_move = move_probabilities_.weight_1_move,
            .weight_2_swap = weight_2_swap,
            .weight_kempe = move_probabilities_.weight_kempe,
        },
        owner_label_
    );
  }
  void set_weight_kempe(double weight_kempe) {
    move_probabilities_.set(
        {
            .weight_1_move = move_probabilities_.weight_1_move,
            .weight_2_swap = move_probabilities_.weight_2_swap,
            .weight_kempe = weight_kempe,
        },
        owner_label_
    );
  }
  void set_move_weights(MoveProbabilities weights) {
    move_probabilities_.set(weights, owner_label_);
  }

  friend auto operator==(const TrajectoryMoveParams&, const TrajectoryMoveParams&) noexcept
      -> bool = default;

protected:
  explicit constexpr TrajectoryMoveParams(
      std::string_view owner_label,
      MoveProbabilities move_probabilities = DEFAULT_TRAJECTORY_MOVE_PROBABILITIES
  ) noexcept
      : move_probabilities_(move_probabilities),
        owner_label_(owner_label) {}

private:
  MoveProbabilities move_probabilities_;
  std::string_view owner_label_;
};

}  // namespace cetp::slots
