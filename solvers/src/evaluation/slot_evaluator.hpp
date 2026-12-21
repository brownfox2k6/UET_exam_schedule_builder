#pragma once

#include <cmath>
#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::evaluation {

struct ScheduleDiagnostics;

/** Decomposed Stage-1 objective terms for a complete feasible schedule. */
struct PenaltyBreakdown {
  // NOLINTBEGIN(*-non-private-*)
  double proximity_penalty = 0.0;
  double high_load_penalty = 0.0;
  // NOLINTEND(*-non-private-*)

  [[nodiscard]] constexpr auto total() const noexcept -> double {
    return proximity_penalty + high_load_penalty;
  }

  friend auto operator==(const PenaltyBreakdown&, const PenaltyBreakdown&) noexcept
      -> bool = default;
};

/** Read-only view of an active Stage-1 schedule paired with its precomputed slot loads. */
struct SlotScheduleView {
  ScheduleView schedule;
  const Matrix<SlotLoad>* slot_loads = nullptr;
};

/** Net `SlotLoad` change applied to the destination slot (and negated on the source slot). */
struct PoolLoadDelta {
  PoolId pool = INVALID_POOL;
  SlotLoad delta;
};

/**
 * Input subset, destination slots, and pre-aggregated room-pool deltas for
 * `SlotEvaluator::delta_symmetric_reassignments`.
 *
 * `pool_deltas` represents net load changes added to `target_slot` (and subtracted from
 * `source_slot`).
 */
struct SymmetricReassignment {
  SlotId source_slot = UNASSIGNED_SLOT;
  SlotId target_slot = UNASSIGNED_SLOT;
  Span<const ExamId> exams;
  Span<const SlotId> new_slots;
  Span<const uint8_t> in_subset;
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

  [[nodiscard]] auto problem() const noexcept -> const ProblemData& { return *problem_; }

  /**
   * Adds incremental proximity-penalty contributions of assigning `exam` to `assigned_slot` into
   * `proximity_delta` for every unassigned conflicting neighbor across all other slots.
   */
  void accumulate_proximity_deltas(
      ExamId exam,
      SlotId assigned_slot,
      ScheduleView schedule,
      Matrix<double>& proximity_delta
  ) const;

  /**
   * Computes the exact decomposed Stage-1 penalty reusing precomputed per-slot room-pool loads
   * (zero heap allocations).
   */
  [[nodiscard]] auto evaluate_schedule_breakdown(SlotScheduleView state) const -> PenaltyBreakdown;

  /**
   * Computes the exact total Stage-1 penalty reusing precomputed per-slot room-pool loads
   * (zero heap allocations).
   */
  [[nodiscard]] auto evaluate_schedule(SlotScheduleView state) const -> double;

  /** Computes the total Stage-1 penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_move(SlotScheduleView state, ExamId exam, SlotId new_slot) const
      -> double;

  /** Computes the soft high-load penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_high_load_move(
      SlotScheduleView state,
      ExamId exam,
      SlotId new_slot
  ) const -> double;

  /** Computes the total Stage-1 penalty change of swapping the slots of `exam_1` and `exam_2`. */
  [[nodiscard]] auto delta_swap(SlotScheduleView state, ExamId exam_1, ExamId exam_2) const
      -> double;

  /**
   * Computes the total Stage-1 penalty change of a two-slot symmetric reassignment (such as a
   * Kempe chain) whose internal edges preserve pairwise time distance.
   */
  [[nodiscard]] auto delta_symmetric_reassignments(
      SlotScheduleView state,
      SymmetricReassignment reassignment
  ) const -> double;

private:
  struct SingleMoveQuery {
    ExamId exam = INVALID_EXAM;
    SlotId new_slot = UNASSIGNED_SLOT;
    ExamId ignore_exam = INVALID_EXAM;
  };

  [[nodiscard]] auto has_high_load_penalty() const noexcept -> bool {
    return high_load_penalty_weight_ > 0.0;
  }

  [[nodiscard]] auto pool_load_penalty(PoolId pool, SlotLoad load) const noexcept -> double;

  [[nodiscard]] auto pool_load_delta(
      const Matrix<SlotLoad>& slot_loads,
      SlotId slot,
      PoolId pool,
      SlotLoad delta
  ) const noexcept -> double;

  [[nodiscard]] auto evaluate_proximity_penalty(ScheduleView schedule) const -> double;

  [[nodiscard]] auto evaluate_high_load_penalty(const Matrix<SlotLoad>& slot_loads) const -> double;

  [[nodiscard]] auto delta_single(ScheduleView schedule, SingleMoveQuery query) const -> double;

  [[nodiscard]] auto delta_swap_high_load(
      SlotScheduleView state,
      ExamId exam_1,
      ExamId exam_2
  ) const -> double;

  [[nodiscard]] auto delta_symmetric_high_load(
      SlotScheduleView state,
      SymmetricReassignment reassignment
  ) const -> double;

  struct PoolLoadPenaltyCurve {
    double room_threshold = INFINITY;
    double room_scale = 0.0;
    double seat_threshold = INFINITY;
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

/** Non-throwing Stage-1 feasibility and objective diagnostics for any complete schedule. */
struct ScheduleDiagnostics {
  // NOLINTBEGIN(*-non-private-*)
  double proximity_penalty = 0.0;
  double high_load_penalty = 0.0;
  int student_conflicts = 0;
  int student_conflict_pairs = 0;
  int pool_violations = 0;
  int infeasible_slot_assignments = 0;
  // NOLINTEND(*-non-private-*)

  [[nodiscard]] constexpr auto total_penalty() const noexcept -> double {
    return proximity_penalty + high_load_penalty;
  }

  [[nodiscard]] constexpr auto stage_1_feasible() const noexcept -> bool {
    return student_conflicts == 0 && pool_violations == 0 && infeasible_slot_assignments == 0;
  }

  auto operator==(const ScheduleDiagnostics&) const -> bool = default;
};

/**
 * Diagnoses a complete schedule against Stage-1 rules without throwing on feasibility violations.
 *
 * Throws `std::invalid_argument` only for structural input errors (schedule length mismatch or
 * out-of-range slot index). Conflicting exam pairs occupying the same slot are counted in
 * `student_conflicts` and `student_conflict_pairs` and excluded from `proximity_penalty`.
 */
[[nodiscard]] auto diagnose_schedule(
    const ProblemData& problem,
    const Schedule& schedule,
    const Params& params
) -> ScheduleDiagnostics;

/** Validates `schedule` against Stage-1 rules and returns its exact Stage-1 penalty. */
[[nodiscard]] auto evaluate_schedule(
    const ProblemData& problem,
    const Schedule& schedule,
    const Params& params
) -> double;

}  // namespace cetp::evaluation
