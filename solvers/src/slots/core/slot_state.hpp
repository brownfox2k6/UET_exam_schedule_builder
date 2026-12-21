#pragma once

#include <cassert>
#include <random>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "utils/available_set.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/** Single exam reassignment from `old_slot` to `new_slot`. */
struct ExamTransition {
  ExamId exam = INVALID_EXAM;
  SlotId old_slot = UNASSIGNED_SLOT;
  SlotId new_slot = UNASSIGNED_SLOT;
};

/**
 * Feasible neighborhood move proposal backed by a `NeighborhoodSampler`'s reusable buffer.
 *
 * `transitions` remains valid until the next `NeighborhoodSampler::sample` call on the
 * same sampler; callers that retain a move across samples must copy its transitions into
 * their own reusable storage.
 */
struct NeighborhoodMove {
  Span<const ExamTransition> transitions;
  double delta = 0.0;
};

/**
 * Mutable Stage-1 feasible schedule state used by slot-scheduling metaheuristics.
 *
 * Encapsulates student-conflict counts, per-exam conflict-free slots, unified Stage-1 capacity
 * loads (pool 0 = global, pools 1+ = restricted room subsets), exact incremental penalty, and
 * atomic reassignment primitives.
 */
class SlotState {
public:
  explicit SlotState(const evaluation::SlotEvaluator& evaluator);
  ~SlotState() = default;
  SlotState(const SlotState&) = delete;
  auto operator=(const SlotState&) -> SlotState& = delete;
  SlotState(SlotState&&) noexcept = default;
  auto operator=(SlotState&&) noexcept -> SlotState& = default;

  void reset();
  void load(const Schedule& schedule);

  void assign(ExamId exam, SlotId slot, double precomputed_delta);

  [[nodiscard]] auto problem() const noexcept -> const ProblemData& { return *problem_; }
  [[nodiscard]] auto assigned_slots() const noexcept -> const Schedule& { return assigned_slots_; }
  [[nodiscard]] auto assigned_slot(ExamId exam) const noexcept -> SlotId {
    return assigned_slots_[exam];
  }
  [[nodiscard]] auto penalty() const noexcept -> double { return penalty_; }

  /**
   * Evaluates the exact Stage-1 penalty breakdown via zero-allocation `SlotScheduleView` without
   * mutating internal penalty state.
   */
  [[nodiscard]] auto exact_penalty_breakdown() const -> evaluation::PenaltyBreakdown;

  /**
   * Evaluates the exact Stage-1 penalty breakdown via zero-allocation `SlotScheduleView`, updates
   * internal penalty state, resets `mutation_count_` to 0, and returns the exact breakdown.
   */
  auto recompute_exact_penalty_breakdown() -> evaluation::PenaltyBreakdown;

  /**
   * Evaluates the exact Stage-1 penalty via zero-allocation `SlotScheduleView`, updates internal
   * penalty state, resets `mutation_count_` to 0, and returns the exact total penalty.
   */
  auto recompute_exact_penalty() -> double;

  [[nodiscard]] auto conflict_free_slots(ExamId exam) const -> Span<const SlotId> {
    return available_slots_by_exam_[exam];
  }
  [[nodiscard]] auto conflict_free_count(ExamId exam) const -> int {
    return available_slots_by_exam_.get_available_count(exam);
  }
  [[nodiscard]] auto is_conflict_free(ExamId exam, SlotId slot) const -> bool {
    return available_slots_by_exam_.is_available(exam, slot);
  }
  [[nodiscard]] auto is_slot_tight(SlotId slot) const noexcept -> bool {
    return slot_tight_pools_[slot] > 0;
  }
  [[nodiscard]] auto slot_load(SlotId slot, PoolId pool) const noexcept -> SlotLoad {
    return slot_loads_[slot, pool];
  }

  [[nodiscard]] auto can_fit_capacity(ExamId exam, SlotId slot) const -> bool;

  /** Total Stage-1 penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_penalty(ExamId exam, SlotId new_slot) const -> double;

  /** Soft high-load penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_high_load_penalty(ExamId exam, SlotId new_slot) const -> double;

  /** Atomically applies a feasible neighborhood move with its precomputed `delta`. */
  void apply(const NeighborhoodMove& move);

private:
  friend class NeighborhoodSampler;

  [[nodiscard]] auto has_feasible_slot(ExamId exam, SlotId slot) const -> bool {
    return available_slots_by_exam_.has_option(exam, slot);
  }
  [[nodiscard]] auto conflict_count(ExamId exam, SlotId slot) const noexcept -> int {
    return conflicting_exams_count_[exam, slot];
  }
  [[nodiscard]] auto fits_load_delta(SlotId slot, PoolId pool, SlotLoad delta) const -> bool {
    return problem_->pool_limits[pool].accepts(slot_loads_[slot, pool] + delta);
  }
  [[nodiscard]] auto sample_other_conflict_free_slot(ExamId exam, std::mt19937& random_engine) const
      -> SlotId {
    const SlotId current_slot = assigned_slots_[exam];
    assert(current_slot != UNASSIGNED_SLOT);
    return available_slots_by_exam_.sample_available_excluding(exam, current_slot, random_engine);
  }
  [[nodiscard]] auto sample_other_feasible_slot(ExamId exam, std::mt19937& random_engine) const
      -> SlotId {
    const SlotId current_slot = assigned_slots_[exam];
    assert(current_slot != UNASSIGNED_SLOT);
    return available_slots_by_exam_.sample_initial_excluding(exam, current_slot, random_engine);
  }
  [[nodiscard]] auto delta_swap(ExamId exam_1, ExamId exam_2) const -> double;
  [[nodiscard]] auto delta_symmetric_reassignments(
      evaluation::SymmetricReassignment reassignment
  ) const -> double;

  [[nodiscard]] auto schedule_view() const noexcept -> evaluation::SlotScheduleView {
    return {.schedule = assigned_slots_, .slot_loads = &slot_loads_};
  }
  [[nodiscard]] auto can_assign(ExamId exam, SlotId slot) const -> bool;
  void update_slot_tightness(SlotId slot, PoolId pool, SlotLoad previous_load, SlotLoad new_load);
  void place_exam(ExamId exam, SlotId slot);
  void remove_exam(ExamId exam);
  void record_penalty_delta(double delta);

  const ProblemData* problem_ = nullptr;
  const evaluation::SlotEvaluator* evaluator_ = nullptr;

  Matrix<int> conflicting_exams_count_;
  Schedule assigned_slots_;
  AvailableSet available_slots_by_exam_;
  Matrix<SlotLoad> slot_loads_;
  Vector<SlotLoad> pool_max_demands_;
  Vector<int> slot_tight_pools_;

  static constexpr int RECOMPUTE_PENALTY_INTERVAL = 4096;

  double penalty_ = 0.0;
  int mutation_count_ = 0;
};

}  // namespace cetp::slots
