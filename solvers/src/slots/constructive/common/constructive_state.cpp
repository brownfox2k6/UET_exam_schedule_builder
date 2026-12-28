#include "slots/constructive/common/constructive_state.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <compare>
#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/room_pool.hpp"
#include "domain/types.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/core/tolerance.hpp"
#include "utils/limits.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {
namespace {

/** Orders unscheduled exams by remaining feasible slots, conflicts, and enrollment. */
struct ExamPriority {
  int feasible_slot_count = I32_MAX;
  int conflict_degree = I32_MIN;
  int weighted_conflict_degree = I32_MIN;
  int student_count = I32_MIN;

  [[nodiscard]] friend constexpr auto operator<=>(
      const ExamPriority& left,
      const ExamPriority& right
  ) noexcept -> std::strong_ordering {
    // Fewer feasible slots => higher priority.
    if (const auto ordering = right.feasible_slot_count <=> left.feasible_slot_count;
        ordering != 0) {
      return ordering;
    }
    // Larger conflict degree => higher priority.
    if (const auto ordering = left.conflict_degree <=> right.conflict_degree; ordering != 0) {
      return ordering;
    }
    // Larger weighted conflict degree => higher priority.
    if (const auto ordering = left.weighted_conflict_degree <=> right.weighted_conflict_degree;
        ordering != 0) {
      return ordering;
    }
    // Larger student count => higher priority.
    return left.student_count <=> right.student_count;
  }
};

}  // namespace

ConstructiveState::ConstructiveState(const evaluation::SlotEvaluator& evaluator)
    : state_(evaluator),
      evaluator_(&evaluator),
      proximity_delta_(evaluator.problem()->exams.count(), evaluator.problem()->slots.count(), 0.0),
      pool_peak_loads_(evaluator.problem()->room_pools.count(), SlotLoad{}),
      slot_in_tight_list_(evaluator.problem()->slots.count(), uint8_t{0}) {
  tight_slots_.reserve(evaluator.problem()->slots.count());
  reset();
}

void ConstructiveState::reset() {
  if (is_clean_) {
    return;
  }
  state_.reset();
  proximity_delta_.fill(0.0);
  std::ranges::fill(pool_peak_loads_, SlotLoad{});
  tight_slots_.clear();
  std::ranges::fill(slot_in_tight_list_, uint8_t{0});

  for (SlotId slot : problem().slots.ids()) {
    record_tight_slot(slot);
  }
  is_clean_ = true;
}

void ConstructiveState::record_tight_slot(SlotId slot) {
  if (slot_in_tight_list_[slot] == 0 && state_.is_slot_tight(slot)) {
    slot_in_tight_list_[slot] = 1;
    tight_slots_.push_back(slot);
  }
}

auto ConstructiveState::can_fit_peak_loads(ExamId exam) const noexcept -> bool {
  return std::ranges::all_of(
      problem().exams.pool_demands[exam], [&](const PoolDemand& demand) -> bool {
        return problem().room_pools.limits[demand.pool].accepts(
            pool_peak_loads_[demand.pool] + demand.load
        );
      }
  );
}

auto ConstructiveState::count_feasible_slots_capped(ExamId exam, int max_count) const noexcept
    -> int {
  const int conflict_free_count = state_.conflict_free_count(exam);
  if (tight_slots_.empty() || can_fit_peak_loads(exam)) {
    return conflict_free_count;
  }
  if (tight_slots_.size() < conflict_free_count) {
    if (conflict_free_count - tight_slots_.size() > max_count) {
      return max_count + 1;
    }
    int blocked_count = 0;
    for (SlotId slot : tight_slots_) {
      if (state_.is_conflict_free(exam, slot) && !state_.can_fit_capacity(exam, slot)) {
        ++blocked_count;
      }
    }
    return conflict_free_count - blocked_count;
  }
  int feasible_count = 0;
  for (SlotId slot : state_.conflict_free_slots(exam)) {
    if (state_.can_fit_capacity(exam, slot) && ++feasible_count > max_count) {
      return feasible_count;
    }
  }
  return feasible_count;
}

void ConstructiveState::collect_feasible_slots(ExamId exam, Vector<SlotId>& feasible_slots) const {
  feasible_slots.clear();
  if (tight_slots_.empty() || can_fit_peak_loads(exam)) {
    feasible_slots.assign_range(state_.conflict_free_slots(exam));
    return;
  }
  for (SlotId slot : state_.conflict_free_slots(exam)) {
    if (state_.can_fit_capacity(exam, slot)) {
      feasible_slots.push_back(slot);
    }
  }
}

auto ConstructiveState::select_next_exam() const noexcept -> ExamId {
  // Ordering from van Bulck et al., DOI 10.1007/s10951-023-00799-1, tightened with capacity.
  // Forward-checking dead-end short-circuit: if any unscheduled exam has 0 feasible slots,
  // construction cannot succeed from this state so return it immediately.
  const ProblemData& problem_data = problem();
  ExamId best_exam = INVALID_EXAM;
  ExamPriority best_priority{};
  for (ExamId exam : problem_data.exams.ids()) {
    if (state_.assigned_slot(exam) != UNASSIGNED_SLOT) {
      continue;
    }
    if (state_.conflict_free_count(exam) == 0) {
      return exam;
    }
    const int feasibility_cap =
        best_exam == INVALID_EXAM ? problem_data.slots.count() : best_priority.feasible_slot_count;
    const int feasible_count = count_feasible_slots_capped(exam, feasibility_cap);
    if (feasible_count == 0) {
      return exam;
    }
    if (feasible_count > best_priority.feasible_slot_count) {
      continue;
    }
    const ExamPriority priority{
        .feasible_slot_count = feasible_count,
        .conflict_degree = problem_data.conflicts.degree(exam),
        .weighted_conflict_degree = problem_data.conflicts.weighted_degree(exam),
        .student_count = problem_data.exams.student_counts[exam],
    };
    if (priority > best_priority) {
      best_exam = exam;
      best_priority = priority;
    }
  }
  return best_exam;
}

auto ConstructiveState::delta_penalty(ExamId exam, SlotId slot) const noexcept -> double {
  const double delta = proximity_delta_[exam, slot] + state_.delta_high_load_penalty(exam, slot);
  assert(std::abs(delta - state_.delta_penalty(exam, slot)) <= penalty_tolerance(delta));
  return delta;
}

void ConstructiveState::assign(ExamId exam, SlotId slot, double precomputed_delta) {
  is_clean_ = false;
  state_.assign(exam, slot, precomputed_delta);
  for (const PoolDemand& demand : problem().exams.pool_demands[exam]) {
    const SlotLoad load = state_.slot_load(slot, demand.pool);
    SlotLoad& peak = pool_peak_loads_[demand.pool];
    peak.min_seats = std::max(peak.min_seats, load.min_seats);
    peak.min_rooms = std::max(peak.min_rooms, load.min_rooms);
  }
  record_tight_slot(slot);
  evaluator_->accumulate_proximity_deltas(exam, slot, state_.assigned_slots(), proximity_delta_);
}

}  // namespace cetp::slots
