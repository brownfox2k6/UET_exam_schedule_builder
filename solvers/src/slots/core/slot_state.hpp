#pragma once

#include <cassert>
#include <cstdint>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "domain/room_pool.hpp"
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
 * Feasible neighborhood move proposal backed by a caller-owned reusable transition buffer.
 *
 * `transitions` remains valid until the caller reuses that buffer for the next proposal; callers
 * that retain a move across proposals must copy its transitions into their own reusable storage.
 */
struct NeighborhoodMove {
  Span<const ExamTransition> transitions;
  double delta = 0.0;
};

class SlotState;

/**
 * Opaque reusable scratch buffers for `SlotState::evaluate_swap` and
 * `SlotState::evaluate_kempe_chain` so repeated evaluations perform zero hot-loop heap allocations.
 */
class MoveScratch {
public:
  explicit MoveScratch(const ProblemData& problem);
  ~MoveScratch() = default;
  MoveScratch(const MoveScratch&) = delete;
  auto operator=(const MoveScratch&) -> MoveScratch& = delete;
  MoveScratch(MoveScratch&&) noexcept = default;
  auto operator=(MoveScratch&&) noexcept -> MoveScratch& = default;

private:
  friend class SlotState;

  static constexpr int UNSET_INDEX = -1;

  Vector<uint8_t> in_chain_;
  Vector<ExamId> exams_;
  Vector<SlotId> destination_slots_;
  Vector<int> pool_delta_index_;
  Vector<PoolLoadDelta> touched_pool_deltas_;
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
  SlotState(const evaluation::SlotEvaluator&&) = delete;
  ~SlotState() = default;
  SlotState(const SlotState&) = delete;
  auto operator=(const SlotState&) -> SlotState& = delete;
  SlotState(SlotState&&) noexcept = default;
  auto operator=(SlotState&&) noexcept -> SlotState& = default;

  void reset() noexcept;
  void load(ScheduleView schedule) noexcept;

  void assign(ExamId exam, SlotId slot, double precomputed_delta) noexcept;

  [[nodiscard]] auto problem() const noexcept -> const ProblemData& { return *problem_; }
  [[nodiscard]] auto assigned_slots() const noexcept -> const Schedule& { return assigned_slots_; }
  [[nodiscard]] auto assigned_slot(ExamId exam) const noexcept -> SlotId {
    return assigned_slots_[exam];
  }
  [[nodiscard]] auto penalty() const noexcept -> double { return penalty_; }

  /**
   * Evaluates the exact Stage-1 penalty breakdown via zero-allocation `SlotScheduleView`, updates
   * internal penalty state, resets `mutation_count_` to 0, and returns the exact breakdown.
   */
  auto recompute_exact_penalty_breakdown() noexcept -> evaluation::PenaltyBreakdown;

  /**
   * Evaluates the exact Stage-1 penalty via zero-allocation `SlotScheduleView`, updates internal
   * penalty state, resets `mutation_count_` to 0, and returns the exact total penalty.
   */
  auto recompute_exact_penalty() noexcept -> double;

  [[nodiscard]] auto conflict_free_slots(ExamId exam) const noexcept -> Span<const SlotId> {
    return available_slots_by_exam_[exam];
  }
  [[nodiscard]] auto conflict_free_count(ExamId exam) const noexcept -> int {
    return available_slots_by_exam_.get_available_count(exam);
  }
  [[nodiscard]] auto is_conflict_free(ExamId exam, SlotId slot) const noexcept -> bool {
    return available_slots_by_exam_.is_available(exam, slot);
  }
  [[nodiscard]] auto is_slot_tight(SlotId slot) const noexcept -> bool {
    return slot_tight_pools_[slot] > 0;
  }
  [[nodiscard]] auto slot_load(SlotId slot, PoolId pool) const noexcept -> SlotLoad {
    return slot_loads_[slot, pool];
  }

  [[nodiscard]] auto can_fit_capacity(ExamId exam, SlotId slot) const noexcept -> bool;

  [[nodiscard]] auto sample_other_conflict_free_slot(
      ExamId exam,
      std::mt19937& random_engine
  ) const noexcept -> SlotId {
    const SlotId current_slot = assigned_slots_[exam];
    assert(current_slot != UNASSIGNED_SLOT);
    return available_slots_by_exam_.sample_available_excluding(exam, current_slot, random_engine);
  }
  [[nodiscard]] auto sample_other_feasible_slot(
      ExamId exam,
      std::mt19937& random_engine
  ) const noexcept -> SlotId {
    const SlotId current_slot = assigned_slots_[exam];
    assert(current_slot != UNASSIGNED_SLOT);
    return available_slots_by_exam_.sample_initial_excluding(exam, current_slot, random_engine);
  }

  /** Total Stage-1 penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_penalty(ExamId exam, SlotId new_slot) const noexcept -> double;

  /** Soft high-load penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_high_load_penalty(ExamId exam, SlotId new_slot) const noexcept -> double;

  /**
   * Returns the Stage-1 penalty delta of moving `exam` to conflict-free `new_slot` if Stage-1
   * capacity bounds hold, or `std::nullopt` otherwise.
   */
  [[nodiscard]] auto evaluate_single_move(ExamId exam, SlotId new_slot) const noexcept
      -> std::optional<double>;

  /**
   * Returns the Stage-1 penalty delta of swapping `exam_1` and `exam_2` if the swap satisfies
   * Stage-1 feasibility, or `std::nullopt` otherwise.
   */
  [[nodiscard]] auto evaluate_swap(ExamId exam_1, ExamId exam_2, MoveScratch& scratch) const
      -> std::optional<double>;

  /**
   * Builds and evaluates the Kempe chain moving `seed_exam` to `target_slot` using reusable
   * `scratch` storage. When feasible, populates `transitions` and returns the Stage-1 delta;
   * otherwise returns `std::nullopt`.
   */
  [[nodiscard]] auto evaluate_kempe_chain(
      ExamId seed_exam,
      SlotId target_slot,
      MoveScratch& scratch,
      Vector<ExamTransition>& transitions
  ) const -> std::optional<double>;

  /** Atomically applies a feasible neighborhood move with its precomputed `delta`. */
  void apply(const NeighborhoodMove& move) noexcept;

private:
  [[nodiscard]] auto fits_load_delta(SlotId slot, PoolId pool, SlotLoad delta) const noexcept
      -> bool {
    return problem_->room_pools.limits[pool].accepts(slot_loads_[slot, pool] + delta);
  }

  void accumulate_pool_deltas(ExamId exam, bool moves_to_target, MoveScratch& scratch) const;

  [[nodiscard]] auto build_kempe_chain(
      ExamId seed_exam,
      SlotId target_slot,
      MoveScratch& scratch
  ) const -> bool;

  [[nodiscard]] auto schedule_view() const noexcept -> evaluation::SlotScheduleView {
    return {.schedule = assigned_slots_, .slot_loads = &slot_loads_};
  }

  [[nodiscard]] auto can_assign(ExamId exam, SlotId slot) const noexcept -> bool;
  void update_slot_tightness(
      SlotId slot,
      PoolId pool,
      SlotLoad previous_load,
      SlotLoad new_load
  ) noexcept;

  void place_exam(ExamId exam, SlotId slot) noexcept;
  void remove_exam(ExamId exam) noexcept;
  void record_penalty_delta(double delta) noexcept;

  const ProblemData* problem_ = nullptr;
  const evaluation::SlotEvaluator* evaluator_ = nullptr;

  Matrix<int> conflicting_exams_count_;
  Schedule assigned_slots_;
  AvailableSet available_slots_by_exam_;
  Matrix<SlotLoad> slot_loads_;
  Vector<SlotLoad> pool_max_demands_;
  Vector<int> slot_tight_pools_;
  int base_tight_pools_ = 0;

  static constexpr int RECOMPUTE_PENALTY_INTERVAL = 4096;

  double penalty_ = 0.0;
  int mutation_count_ = 0;
};

}  // namespace cetp::slots
