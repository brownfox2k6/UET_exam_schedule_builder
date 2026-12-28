#pragma once

#include <cmath>
#include <string_view>

#include "utils/exception.hpp"

namespace cetp::slots {

/** Normalized simplex weights for 1-move, 2-swap, and Kempe-chain neighborhood sampling. */
struct MoveWeights {
  double weight_1_move = 0.7;
  double weight_2_swap = 0.15;
  double weight_kempe = 0.15;

  void set(MoveWeights candidate, std::string_view owner_label) {
    if (!std::isfinite(candidate.weight_1_move) || candidate.weight_1_move < 0.0
        || !std::isfinite(candidate.weight_2_swap) || candidate.weight_2_swap < 0.0
        || !std::isfinite(candidate.weight_kempe) || candidate.weight_kempe < 0.0) {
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

  friend auto operator==(const MoveWeights&, const MoveWeights&) noexcept -> bool = default;
};

/** Non-polymorphic mixin for validated, normalized `MoveWeights` accessors. */
class TrajectoryMoveParams {
public:
  [[nodiscard]] auto move_weights() const noexcept -> const MoveWeights& { return move_weights_; }
  [[nodiscard]] auto weight_1_move() const noexcept -> double {
    return move_weights_.weight_1_move;
  }
  [[nodiscard]] auto weight_2_swap() const noexcept -> double {
    return move_weights_.weight_2_swap;
  }
  [[nodiscard]] auto weight_kempe() const noexcept -> double { return move_weights_.weight_kempe; }

  void set_weight_1_move(double weight_1_move) {
    move_weights_.set(
        {
            .weight_1_move = weight_1_move,
            .weight_2_swap = move_weights_.weight_2_swap,
            .weight_kempe = move_weights_.weight_kempe,
        },
        owner_label_
    );
  }
  void set_weight_2_swap(double weight_2_swap) {
    move_weights_.set(
        {
            .weight_1_move = move_weights_.weight_1_move,
            .weight_2_swap = weight_2_swap,
            .weight_kempe = move_weights_.weight_kempe,
        },
        owner_label_
    );
  }
  void set_weight_kempe(double weight_kempe) {
    move_weights_.set(
        {
            .weight_1_move = move_weights_.weight_1_move,
            .weight_2_swap = move_weights_.weight_2_swap,
            .weight_kempe = weight_kempe,
        },
        owner_label_
    );
  }
  void set_move_weights(MoveWeights weights) { move_weights_.set(weights, owner_label_); }

  friend auto operator==(const TrajectoryMoveParams&, const TrajectoryMoveParams&) noexcept
      -> bool = default;

protected:
  explicit constexpr TrajectoryMoveParams(
      std::string_view owner_label,
      MoveWeights move_weights = {}
  ) noexcept
      : move_weights_(move_weights),
        owner_label_(owner_label) {}
  constexpr TrajectoryMoveParams(const TrajectoryMoveParams&) noexcept = default;
  constexpr auto operator=(const TrajectoryMoveParams&) noexcept -> TrajectoryMoveParams& = default;
  constexpr TrajectoryMoveParams(TrajectoryMoveParams&&) noexcept = default;
  constexpr auto operator=(TrajectoryMoveParams&&) noexcept -> TrajectoryMoveParams& = default;
  ~TrajectoryMoveParams() = default;

private:
  MoveWeights move_weights_;
  std::string_view owner_label_;
};

}  // namespace cetp::slots
