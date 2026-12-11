#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "evaluation/params.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::evaluation {

/** Input subset and destination slots for `SlotEvaluator::delta_symmetric_reassignments`. */
struct SymmetricReassignment {
  Span<const int> exams;
  Span<const int> new_slots;
  Span<const uint8_t> in_subset;
};

/**
 * Immutable proximity-penalty model for a `ProblemData` instance.
 *
 * Precomputes pairwise time-proximity penalties and per-edge static conflict weights
 * (`shared_students * (credits_i + credits_j)`) once per search run so full evaluation and
 * incremental deltas share a single exact formula.
 */
class SlotEvaluator {
public:
  SlotEvaluator(const ProblemData& problem, const Params& params);

  [[nodiscard]] auto problem() const noexcept -> const ProblemData& { return *problem_; }
  [[nodiscard]] auto proximity_penalty(int slot_1, int slot_2) const noexcept -> double {
    return proximity_penalties_[slot_1, slot_2];
  }
  [[nodiscard]] auto conflict_weights(int exam) const -> Span<const double> {
    return conflict_weights_[exam];
  }
  [[nodiscard]] auto has_high_load_penalty() const noexcept -> bool {
    return high_load_penalty_weight_ > 0.0;
  }
  [[nodiscard]] auto pool_load_penalty(int pool, SlotLoad load) const noexcept -> double;

  /** Computes the exact total Stage-1 penalty (proximity + soft high-load) for a schedule. */
  [[nodiscard]] auto evaluate_schedule(Span<const int> schedule) const -> double;

  /** Computes the penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_move(Span<const int> schedule, int exam, int new_slot) const -> double;

  /** Computes the penalty change of swapping the assigned slots of `exam_1` and `exam_2`. */
  [[nodiscard]] auto delta_swap(Span<const int> schedule, int exam_1, int exam_2) const -> double;

  /**
   * Computes the penalty change of moving a subset of exams (such as a Kempe chain) whose
   * internal edges preserve pairwise time distance.
   */
  [[nodiscard]] auto delta_symmetric_reassignments(
      Span<const int> schedule,
      SymmetricReassignment reassignment
  ) const -> double;

private:
  struct SingleMoveQuery {
    int exam = -1;
    int new_slot = -1;
    int ignore_exam = -1;
  };

  [[nodiscard]] auto evaluate_high_load_penalty(Span<const int> schedule) const -> double;
  [[nodiscard]] auto delta_single(Span<const int> schedule, SingleMoveQuery query) const -> double;

  const ProblemData* problem_ = nullptr;
  Matrix<double> proximity_penalties_;
  JaggedArray<double> conflict_weights_;

  // NOLINTBEGIN(*magic-number*)
  double high_load_penalty_weight_ = 0.0;
  double high_load_threshold_ = 0.8;
  double inv_high_load_headroom_ = 5.0;
  // NOLINTEND(*magic-number*)
};

/** Validates `schedule` against Stage-1 rules and returns its exact proximity penalty. */
[[nodiscard]] auto evaluate_schedule(
    const ProblemData& problem,
    const Vector<int>& schedule,
    const Params& params
) -> double;

}  // namespace cetp::evaluation
