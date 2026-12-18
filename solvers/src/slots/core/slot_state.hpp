#pragma once

#include <cassert>
#include <random>

#include "domain/problem_data.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "utils/available_set.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/** Single exam reassignment from `old_slot` to `new_slot`. */
struct ExamTransition {
  int exam = -1;
  int old_slot = -1;
  int new_slot = -1;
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
  void load(const Vector<int>& schedule);

  void assign(int exam, int slot, double precomputed_delta);

  [[nodiscard]] auto problem() const noexcept -> const ProblemData& { return *problem_; }
  [[nodiscard]] auto assigned_slots() const noexcept -> const Vector<int>& {
    return assigned_slots_;
  }
  [[nodiscard]] auto assigned_slot(int exam) const noexcept -> int { return assigned_slots_[exam]; }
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

  [[nodiscard]] auto conflict_free_slots(int exam) const -> Span<const int> {
    return available_slots_by_exam_[exam];
  }
  [[nodiscard]] auto conflict_free_count(int exam) const -> int {
    return available_slots_by_exam_.get_available_count(exam);
  }
  [[nodiscard]] auto has_feasible_slot(int exam, int slot) const -> bool {
    return available_slots_by_exam_.has_option(exam, slot);
  }
  [[nodiscard]] auto fits_load_delta(int slot, int pool, SlotLoad delta) const -> bool {
    return problem_->pool_limits[pool].accepts(slot_loads_[slot, pool] + delta);
  }

  [[nodiscard]] auto can_fit_capacity(int exam, int slot) const -> bool;

  [[nodiscard]] auto count_feasible_slots(int exam) const -> int;

  /**
   * Counts feasible slots for `exam`, stopping early once the count exceeds `max_count`.
   * Always returns `0` iff no feasible slot exists.
   */
  [[nodiscard]] auto count_feasible_slots_capped(int exam, int max_count) const -> int;

  void collect_feasible_slots(int exam, Vector<int>& feasible_slots) const;

  [[nodiscard]] auto sample_other_conflict_free_slot(int exam, std::mt19937& random_engine) const
      -> int {
    const int current_slot = assigned_slots_[exam];
    assert(current_slot != -1);
    return available_slots_by_exam_.get_random_excluding(exam, current_slot, random_engine);
  }

  [[nodiscard]] auto sample_other_feasible_slot(int exam, std::mt19937& random_engine) const
      -> int {
    const int current_slot = assigned_slots_[exam];
    assert(current_slot != -1);
    return available_slots_by_exam_.get_random_option_excluding(exam, current_slot, random_engine);
  }

  /** Total Stage-1 penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_penalty(int exam, int new_slot) const -> double;

  /** Soft high-load penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_high_load_penalty(int exam, int new_slot) const -> double;

  [[nodiscard]] auto can_swap(int exam_1, int exam_2) const -> bool;

  [[nodiscard]] auto delta_swap(int exam_1, int exam_2) const -> double;

  /** Total Stage-1 penalty change of a two-slot symmetric reassignment. */
  [[nodiscard]] auto delta_symmetric_reassignments(
      evaluation::SymmetricReassignment reassignment
  ) const -> double;

  /** Atomically applies one or more feasible exam transitions with their precomputed `delta`. */
  void apply_reassignments(Span<const ExamTransition> transitions, double precomputed_delta);

private:
  [[nodiscard]] auto schedule_view() const noexcept -> evaluation::SlotScheduleView {
    return {.schedule = assigned_slots_, .slot_loads = &slot_loads_};
  }
  [[nodiscard]] auto can_assign(int exam, int slot) const -> bool;
  [[nodiscard]] auto can_fit_peak_loads(int exam) const -> bool;
  void update_slot_tightness(int slot, int pool, SlotLoad previous_load, SlotLoad new_load);
  void place_exam(int exam, int slot);
  void remove_exam(int exam);
  void record_penalty_delta(double delta);
  [[nodiscard]] auto can_swap_capacity(int exam_1, int exam_2) const -> bool;

  const ProblemData* problem_ = nullptr;
  const evaluation::SlotEvaluator* evaluator_ = nullptr;

  Matrix<int> conflicting_exams_count_;
  Vector<int> assigned_slots_;
  AvailableSet available_slots_by_exam_;
  Matrix<SlotLoad> slot_loads_;
  Vector<SlotLoad> pool_max_demands_;
  Vector<int> slot_tight_pools_;
  Vector<int> tight_slots_;
  Vector<int> tight_slot_positions_;
  Vector<SlotLoad> pool_peak_loads_;
  bool peak_loads_valid_ = true;

  static constexpr int RECOMPUTE_PENALTY_INTERVAL = 4096;

  double penalty_ = 0.0;
  int mutation_count_ = 0;
};

}  // namespace cetp::slots
