#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/room_pool.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "utils/jagged_array.hpp"
#include "utils/limits.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::evaluation {

/** Decomposed Stage-1 objective terms for a complete feasible schedule. */
struct PenaltyBreakdown {
  double proximity_penalty = 0.0;
  double high_load_penalty = 0.0;

  [[nodiscard]] constexpr auto total() const noexcept -> double {
    return proximity_penalty + high_load_penalty;
  }

  friend auto operator==(const PenaltyBreakdown&, const PenaltyBreakdown&) noexcept
      -> bool = default;
};

/** Read-only view of an active Stage-1 schedule paired with its precomputed slot loads. */
struct SlotScheduleStateView {
  ScheduleView schedule;
  const Matrix<SlotLoad>* slot_loads = nullptr;
};

/**
 * Input subset, destination slots, and pre-aggregated room-pool deltas for
 * `SlotEvaluator::delta_symmetric_reassignment`.
 *
 * `pool_deltas` represents net load changes added to `target_slot` (and subtracted from
 * `source_slot`).
 */
struct SymmetricReassignment {
  SlotId source_slot = UNASSIGNED_SLOT;
  SlotId target_slot = UNASSIGNED_SLOT;
  Span<const ExamId> exams;
  Span<const SlotId> new_slots;
  Span<const uint8_t> is_in_subset;
  Span<const PoolLoadDelta> pool_deltas;
};

/**
 * Immutable Stage-1 objective model (proximity penalty + soft high-load penalty) for a
 * `ProblemData` instance.
 *
 * Precomputes pairwise time-proximity penalties and per-edge static conflict weights
 * (`shared_students * (credits_i + credits_j)`) once per search run so full evaluation and
 * incremental deltas share a single exact formula.
 */
class SlotEvaluator {
public:
  SlotEvaluator(const ProblemData& problem, const Params& params);
  SlotEvaluator(const ProblemData&&, const Params&) = delete;
  ~SlotEvaluator() = default;
  SlotEvaluator(const SlotEvaluator&) = delete;
  auto operator=(const SlotEvaluator&) -> SlotEvaluator& = delete;
  SlotEvaluator(SlotEvaluator&&) noexcept = default;
  auto operator=(SlotEvaluator&&) noexcept -> SlotEvaluator& = default;

  [[nodiscard]] auto problem() const noexcept -> const ProblemData* { return problem_; }

  /**
   * Adds incremental proximity-penalty contributions of assigning `exam` to `assigned_slot` into
   * `proximity_deltas` for every unassigned conflicting neighbor across all other slots.
   */
  void accumulate_proximity_deltas(
      ExamId exam,
      SlotId assigned_slot,
      ScheduleView schedule,
      Matrix<double>& proximity_deltas
  ) const noexcept;

  /**
   * Computes the exact decomposed Stage-1 penalty reusing precomputed per-slot room-pool loads
   * (zero heap allocations).
   */
  [[nodiscard]] auto evaluate_schedule_breakdown(SlotScheduleStateView state) const noexcept
      -> PenaltyBreakdown;

  /**
   * Computes the exact total Stage-1 penalty reusing precomputed per-slot room-pool loads
   * (zero heap allocations).
   */
  [[nodiscard]] auto evaluate_schedule(SlotScheduleStateView state) const noexcept -> double;

  /** Computes the total Stage-1 penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_move(
      SlotScheduleStateView state,
      ExamId exam,
      SlotId new_slot
  ) const noexcept -> double;

  /** Computes the soft high-load penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_high_load_move(
      SlotScheduleStateView state,
      ExamId exam,
      SlotId new_slot
  ) const noexcept -> double;

  /** Returns true when soft high-load penalty is enabled (`weight > 0`). */
  [[nodiscard]] auto has_high_load_penalty() const noexcept -> bool {
    return high_load_penalty_weight_ > 0.0;
  }

  /**
   * Computes the total Stage-1 penalty change of swapping `exam_1` and `exam_2`.
   *
   * `pool_deltas` holds precomputed net load changes added to `exam_1`'s slot (and subtracted
   * from `exam_2`'s slot); may be empty when `has_high_load_penalty()` is false.
   */
  [[nodiscard]] auto delta_swap(
      SlotScheduleStateView state,
      ExamId exam_1,
      ExamId exam_2,
      Span<const PoolLoadDelta> pool_deltas
  ) const noexcept -> double;

  /**
   * Computes the total Stage-1 penalty change of a two-slot symmetric reassignment (such as a
   * Kempe chain) whose internal edges preserve pairwise time distance.
   */
  [[nodiscard]] auto delta_symmetric_reassignment(
      SlotScheduleStateView state,
      SymmetricReassignment reassignment
  ) const noexcept -> double;

private:
  struct SingleMoveQuery {
    ExamId exam = INVALID_EXAM;
    SlotId new_slot = UNASSIGNED_SLOT;
    ExamId ignore_exam = INVALID_EXAM;
  };

  [[nodiscard]] auto pool_load_penalty(PoolId pool, SlotLoad load) const noexcept -> double;

  [[nodiscard]] auto pool_load_penalty_delta(
      const Matrix<SlotLoad>& slot_loads,
      SlotId slot,
      PoolId pool,
      SlotLoad delta
  ) const noexcept -> double;

  [[nodiscard]] auto evaluate_proximity_penalty(ScheduleView schedule) const noexcept -> double;

  [[nodiscard]] auto evaluate_high_load_penalty(const Matrix<SlotLoad>& slot_loads) const noexcept
      -> double;

  [[nodiscard]] auto delta_proximity_move(
      ScheduleView schedule,
      SingleMoveQuery query
  ) const noexcept -> double;

  [[nodiscard]] auto delta_two_slot_high_load(
      const Matrix<SlotLoad>& slot_loads,
      SlotId positive_slot,
      SlotId negative_slot,
      Span<const PoolLoadDelta> pool_deltas
  ) const noexcept -> double;

  struct PoolLoadPenaltyCurve {
    double room_threshold = INF;
    double room_scale = 0.0;
    double seat_threshold = INF;
    double seat_scale = 0.0;
  };

  [[nodiscard]] static auto build_pool_load_curves(const ProblemData& problem, const Params& params)
      -> Vector<PoolLoadPenaltyCurve>;

  const ProblemData* problem_ = nullptr;
  Matrix<double> proximity_penalties_;
  JaggedArray<double> conflict_weights_;

  double high_load_penalty_weight_ = 0.0;
  Vector<PoolLoadPenaltyCurve> pool_load_curves_;
};

}  // namespace cetp::evaluation
