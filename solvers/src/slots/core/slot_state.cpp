#include "slots/core/slot_state.hpp"

#include <algorithm>
#include <cassert>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {
namespace {

auto compute_pool_max_demands(const ProblemData& problem) -> Vector<SlotLoad> {
  Vector<SlotLoad> max_demands(problem.num_room_pools, SlotLoad{});
  for (ExamId exam : problem.exams()) {
    for (const PoolDemand& demand : problem.exam_pool_demands[exam]) {
      SlotLoad& entry = max_demands[demand.pool];
      entry.students = std::max(entry.students, demand.load.students);
      entry.min_rooms = std::max(entry.min_rooms, demand.load.min_rooms);
    }
  }
  return max_demands;
}

}  // namespace

SlotState::SlotState(const evaluation::SlotEvaluator& evaluator)
    : problem_(&evaluator.problem()),
      evaluator_(&evaluator),
      conflicting_exams_count_(problem_->num_exams, problem_->num_slots, 0),
      assigned_slots_(problem_->num_exams, UNASSIGNED_SLOT),
      available_slots_by_exam_(problem_->feasible_slots_by_exam, problem_->num_slots),
      slot_loads_(problem_->num_slots, problem_->num_room_pools, SlotLoad{}),
      pool_max_demands_(compute_pool_max_demands(*problem_)),
      slot_tight_pools_(problem_->num_slots, 0) {
  reset();
}

void SlotState::reset() {
  conflicting_exams_count_.fill(0);
  std::ranges::fill(assigned_slots_, UNASSIGNED_SLOT);
  available_slots_by_exam_.reset();
  slot_loads_.fill(SlotLoad{});

  int base_tight_pools = 0;
  for (PoolId pool : problem_->room_pools()) {
    if (!problem_->pool_limits[pool].accepts(pool_max_demands_[pool])) {
      ++base_tight_pools;
    }
  }
  std::ranges::fill(slot_tight_pools_, base_tight_pools);

  penalty_ = 0.0;
  mutation_count_ = 0;
}

void SlotState::load(const Schedule& schedule) {
  assert(schedule.size() == problem_->num_exams);
  reset();
  for (ExamId exam : problem_->exams()) {
    place_exam(exam, schedule[exam]);
  }
  recompute_exact_penalty();
}

void SlotState::update_slot_tightness(
    SlotId slot,
    PoolId pool,
    SlotLoad previous_load,
    SlotLoad new_load
) {
  const CapacityLimit limit = problem_->pool_limits[pool];
  const SlotLoad max_demand = pool_max_demands_[pool];
  const bool was_tight = !limit.accepts(previous_load + max_demand);
  const bool is_tight = !limit.accepts(new_load + max_demand);
  if (was_tight != is_tight) {
    slot_tight_pools_[slot] += is_tight ? 1 : -1;
    assert(slot_tight_pools_[slot] >= 0);
  }
}

void SlotState::assign(ExamId exam, SlotId slot, double precomputed_delta) {
  place_exam(exam, slot);
  penalty_ += precomputed_delta;
}

auto SlotState::can_fit_capacity(ExamId exam, SlotId slot) const -> bool {
  if (slot_tight_pools_[slot] == 0) {
    return true;
  }
  return std::ranges::all_of(
      problem_->exam_pool_demands[exam], [&](const PoolDemand& demand) -> bool {
        return fits_load_delta(slot, demand.pool, demand.load);
      }
  );
}

auto SlotState::can_assign(ExamId exam, SlotId slot) const -> bool {
  return is_conflict_free(exam, slot) && can_fit_capacity(exam, slot);
}

auto SlotState::delta_penalty(ExamId exam, SlotId new_slot) const -> double {
  return evaluator_->delta_move(schedule_view(), exam, new_slot);
}

auto SlotState::delta_high_load_penalty(ExamId exam, SlotId new_slot) const -> double {
  return evaluator_->delta_high_load_move(schedule_view(), exam, new_slot);
}

auto SlotState::can_swap_capacity(ExamId exam_1, ExamId exam_2) const -> bool {
  const SlotId slot_1 = assigned_slots_[exam_1];
  const SlotId slot_2 = assigned_slots_[exam_2];
  return for_each_swap_pool_delta(
      *problem_, exam_1, exam_2, [&](PoolId pool, SlotLoad delta) -> bool {
        return fits_load_delta(slot_1, pool, delta) && fits_load_delta(slot_2, pool, -delta);
      }
  );
}

auto SlotState::can_swap(ExamId exam_1, ExamId exam_2) const -> bool {
  const SlotId slot_1 = assigned_slots_[exam_1];
  const SlotId slot_2 = assigned_slots_[exam_2];
  if (slot_1 == UNASSIGNED_SLOT || slot_2 == UNASSIGNED_SLOT || slot_1 == slot_2) {
    return false;
  }
  if (!available_slots_by_exam_.has_option(exam_1, slot_2)
      || !available_slots_by_exam_.has_option(exam_2, slot_1)) {
    return false;
  }

  // Both exams vacate their current slots simultaneously, so a direct conflict between them does
  // not block the swap.
  const int mutual_conflict = problem_->conflicts_matrix[exam_1, exam_2] > 0 ? 1 : 0;
  const int conflicts_in_slot_1 = conflicting_exams_count_[exam_2, slot_1] - mutual_conflict;
  const int conflicts_in_slot_2 = conflicting_exams_count_[exam_1, slot_2] - mutual_conflict;
  if (conflicts_in_slot_1 != 0 || conflicts_in_slot_2 != 0) {
    return false;
  }

  return can_swap_capacity(exam_1, exam_2);
}

auto SlotState::delta_swap(ExamId exam_1, ExamId exam_2) const -> double {
  return evaluator_->delta_swap(schedule_view(), exam_1, exam_2);
}

auto SlotState::delta_symmetric_reassignments(evaluation::SymmetricReassignment reassignment) const
    -> double {
  return evaluator_->delta_symmetric_reassignments(schedule_view(), reassignment);
}

void SlotState::apply_reassignments(
    Span<const ExamTransition> transitions,
    double precomputed_delta
) {
  assert(!transitions.empty());
  for (const ExamTransition& transition : transitions) {
    assert(assigned_slots_[transition.exam] == transition.old_slot);
    remove_exam(transition.exam);
  }
  for (const ExamTransition& transition : transitions) {
    place_exam(transition.exam, transition.new_slot);
  }
  record_penalty_delta(precomputed_delta);
}

auto SlotState::exact_penalty_breakdown() const -> evaluation::PenaltyBreakdown {
  return evaluator_->evaluate_schedule_breakdown(schedule_view());
}

auto SlotState::recompute_exact_penalty_breakdown() -> evaluation::PenaltyBreakdown {
  mutation_count_ = 0;
  const evaluation::PenaltyBreakdown breakdown = exact_penalty_breakdown();
  penalty_ = breakdown.total();
  return breakdown;
}

auto SlotState::recompute_exact_penalty() -> double {
  return recompute_exact_penalty_breakdown().total();
}

void SlotState::record_penalty_delta(double delta) {
  penalty_ += delta;
  if (++mutation_count_ == RECOMPUTE_PENALTY_INTERVAL) {
    recompute_exact_penalty();
  }
}

void SlotState::place_exam(ExamId exam, SlotId slot) {
  const ProblemData& problem = *problem_;
  assert(exam >= 0 && exam < problem.num_exams);
  assert(slot >= 0 && slot < problem.num_slots);
  assert(assigned_slots_[exam] == UNASSIGNED_SLOT && "Exam must be unassigned");
  assert(can_assign(exam, slot));

  for (ExamId conflict_exam : problem.conflicts_csr[exam].indices) {
    int& count = conflicting_exams_count_[conflict_exam, slot];
    if (count++ == 0 && available_slots_by_exam_.has_option(conflict_exam, slot)) {
      available_slots_by_exam_.remove(conflict_exam, slot);
    }
  }
  for (const PoolDemand& demand : problem.exam_pool_demands[exam]) {
    SlotLoad& load = slot_loads_[slot, demand.pool];
    const SlotLoad previous = load;
    load += demand.load;
    update_slot_tightness(slot, demand.pool, previous, load);
  }
  assigned_slots_[exam] = slot;
}

void SlotState::remove_exam(ExamId exam) {
  const ProblemData& problem = *problem_;
  assert(exam >= 0 && exam < problem.num_exams);
  const SlotId current_slot = assigned_slots_[exam];
  assert(current_slot >= 0 && current_slot < problem.num_slots);

  for (ExamId conflict_exam : problem.conflicts_csr[exam].indices) {
    int& count = conflicting_exams_count_[conflict_exam, current_slot];
    assert(count > 0);
    if (--count == 0 && available_slots_by_exam_.has_option(conflict_exam, current_slot)) {
      available_slots_by_exam_.restore(conflict_exam, current_slot);
    }
  }
  for (const PoolDemand& demand : problem.exam_pool_demands[exam]) {
    SlotLoad& load = slot_loads_[current_slot, demand.pool];
    const SlotLoad previous = load;
    load -= demand.load;
    update_slot_tightness(current_slot, demand.pool, previous, load);
  }
  assigned_slots_[exam] = UNASSIGNED_SLOT;
}

}  // namespace cetp::slots
