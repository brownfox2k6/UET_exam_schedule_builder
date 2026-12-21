#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/matrix.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/**
 * Constructive Stage-1 schedule state shared by DSATUR and ACO.
 *
 * Wraps `SlotState` with monotonic caches that hold only while exams are strictly assigned without
 * removals: incremental per-(exam, slot) proximity deltas, per-pool peak loads, the list of tight
 * slots for fast feasible-slot enumeration/counting, and DSATUR exam selection.
 */
class ConstructiveState {
public:
  explicit ConstructiveState(const evaluation::SlotEvaluator& evaluator);
  ~ConstructiveState() = default;
  ConstructiveState(const ConstructiveState&) = delete;
  auto operator=(const ConstructiveState&) -> ConstructiveState& = delete;
  ConstructiveState(ConstructiveState&&) noexcept = default;
  auto operator=(ConstructiveState&&) noexcept -> ConstructiveState& = default;

  void reset();

  [[nodiscard]] auto problem() const noexcept -> const ProblemData& { return state_.problem(); }
  [[nodiscard]] auto penalty() const noexcept -> double { return state_.penalty(); }
  [[nodiscard]] auto assigned_slots() const noexcept -> const Schedule& {
    return state_.assigned_slots();
  }

  /**
   * Returns the underlying `SlotState` for zero-copy handoff to `SearchRun` or in-place trajectory
   * intensification. Mutating the returned state directly invalidates constructive caches until the
   * next `reset()`.
   */
  [[nodiscard]] auto slot_state() noexcept -> SlotState& {
#ifndef NDEBUG
    cache_valid_ = false;
#endif
    return state_;
  }

  /** Returns the most constrained unscheduled exam or `INVALID_EXAM` for a complete schedule. */
  [[nodiscard]] auto select_next_exam() const -> ExamId;

  void collect_feasible_slots(ExamId exam, Vector<SlotId>& feasible_slots) const;

  /** Cached incremental proximity delta plus exact soft high-load penalty delta. */
  [[nodiscard]] auto delta_penalty(ExamId exam, SlotId slot) const -> double;

  /** Assigns `exam` to `slot` and updates all constructive caches atomically. */
  void assign(ExamId exam, SlotId slot, double precomputed_delta);

private:
  void record_tight_slot(SlotId slot);
  [[nodiscard]] auto can_fit_peak_loads(ExamId exam) const -> bool;
  [[nodiscard]] auto count_feasible_slots_capped(ExamId exam, int max_count) const -> int;

  SlotState state_;
  const evaluation::SlotEvaluator* evaluator_ = nullptr;
  Matrix<double> proximity_delta_;
  Vector<SlotLoad> pool_peak_loads_;
  Vector<uint8_t> slot_in_tight_list_;
  Vector<SlotId> tight_slots_;
#ifndef NDEBUG
  bool cache_valid_ = true;
#endif
};

}  // namespace cetp::slots
