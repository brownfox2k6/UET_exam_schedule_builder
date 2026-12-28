#pragma once

#include <cstdint>
#include <utility>

#include "domain/problem_data.hpp"
#include "domain/room_pool.hpp"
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
  ConstructiveState(const evaluation::SlotEvaluator&&) = delete;
  ~ConstructiveState() = default;
  ConstructiveState(const ConstructiveState&) = delete;
  auto operator=(const ConstructiveState&) -> ConstructiveState& = delete;
  ConstructiveState(ConstructiveState&&) noexcept = default;
  auto operator=(ConstructiveState&&) noexcept -> ConstructiveState& = default;

  void reset();

  [[nodiscard]] auto problem() const noexcept -> const ProblemData& { return state_.problem(); }
  [[nodiscard]] auto penalty() const noexcept -> double { return state_.penalty(); }

  /**
   * Passes the underlying `SlotState` to `callback` for zero-copy handoff (e.g. `SearchRun` or
   * in-place trajectory intensification) and immediately resets constructive caches so they can
   * never drift from `state_`.
   */
  template <typename Callback>
  void with_finalized_state(Callback&& callback) {
    std::forward<Callback>(callback)(state_);
    is_clean_ = false;
    reset();
  }

  /**
   * Returns the most constrained unscheduled exam, or `INVALID_EXAM` on a dead-end (0 feasible
   * slots). Requires at least one unscheduled exam.
   */
  [[nodiscard]] auto select_next_exam() const noexcept -> ExamId;

  void collect_feasible_slots(ExamId exam, Vector<SlotId>& feasible_slots) const;

  /** Cached incremental proximity delta plus exact soft high-load penalty delta. */
  [[nodiscard]] auto delta_penalty(ExamId exam, SlotId slot) const noexcept -> double;

  /** Assigns `exam` to `slot` and updates all constructive caches atomically. */
  void assign(ExamId exam, SlotId slot, double precomputed_delta);

private:
  void record_tight_slot(SlotId slot);
  [[nodiscard]] auto can_fit_peak_loads(ExamId exam) const noexcept -> bool;
  [[nodiscard]] auto count_feasible_slots_capped(ExamId exam, int max_count) const noexcept -> int;

  SlotState state_;
  const evaluation::SlotEvaluator* evaluator_ = nullptr;
  Matrix<double> proximity_delta_;
  Vector<SlotLoad> pool_peak_loads_;
  Vector<uint8_t> slot_in_tight_list_;
  Vector<SlotId> tight_slots_;
  bool is_clean_ = false;
};

}  // namespace cetp::slots
