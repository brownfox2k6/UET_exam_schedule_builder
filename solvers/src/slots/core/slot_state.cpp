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

constexpr int NOT_TIGHT = -1;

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
      slot_tight_pools_(problem_->num_slots, 0),
      tight_slot_positions_(problem_->num_slots, NOT_TIGHT),
      pool_peak_loads_(problem_->num_room_pools, SlotLoad{}) {
  tight_slots_.reserve(problem_->num_slots);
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
  tight_slots_.clear();
  if (base_tight_pools > 0) {
    for (SlotId slot : problem_->slots()) {
      tight_slot_positions_[slot] = slot;
      tight_slots_.push_back(slot);
    }
  } else {
    std::ranges::fill(tight_slot_positions_, NOT_TIGHT);
  }

  std::ranges::fill(pool_peak_loads_, SlotLoad{});
  peak_loads_valid_ = true;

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
  if (was_tight == is_tight) {
    return;
  }
  int& count = slot_tight_pools_[slot];
  if (is_tight) {
    if (count++ == 0) {
      tight_slot_positions_[slot] = tight_slots_.size();
      tight_slots_.push_back(slot);
    }
  } else {
    assert(count > 0);
    if (--count == 0) {
      const int position = tight_slot_positions_[slot];
      assert(position >= 0 && position < tight_slots_.size());
      const SlotId last_slot = tight_slots_.back();
      tight_slots_[position] = last_slot;
      tight_slot_positions_[last_slot] = position;
      tight_slot_positions_[slot] = NOT_TIGHT;
      tight_slots_.pop_back();
    }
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
  return available_slots_by_exam_.is_available(exam, slot) && can_fit_capacity(exam, slot);
}

auto SlotState::can_fit_peak_loads(ExamId exam) const -> bool {
  if (!peak_loads_valid_) {
    return false;
  }
  return std::ranges::all_of(
      problem_->exam_pool_demands[exam], [&](const PoolDemand& demand) -> bool {
        return problem_->pool_limits[demand.pool].accepts(
            pool_peak_loads_[demand.pool] + demand.load
        );
      }
  );
}

auto SlotState::count_feasible_slots(ExamId exam) const -> int {
  return count_feasible_slots_capped(exam, problem_->num_slots);
}

auto SlotState::count_feasible_slots_capped(ExamId exam, int max_count) const -> int {
  const int conflict_free = conflict_free_count(exam);
  if (tight_slots_.empty() || can_fit_peak_loads(exam)) {
    return conflict_free;
  }
  if (tight_slots_.size() < conflict_free) {
    if (conflict_free - tight_slots_.size() > max_count) {
      return max_count + 1;
    }
    int blocked_count = 0;
    for (SlotId slot : tight_slots_) {
      if (available_slots_by_exam_.is_available(exam, slot) && !can_fit_capacity(exam, slot)) {
        ++blocked_count;
      }
    }
    return conflict_free - blocked_count;
  }
  int feasible_count = 0;
  for (SlotId slot : available_slots_by_exam_[exam]) {
    if (can_fit_capacity(exam, slot) && ++feasible_count > max_count) {
      return feasible_count;
    }
  }
  return feasible_count;
}

void SlotState::collect_feasible_slots(ExamId exam, Vector<SlotId>& feasible_slots) const {
  feasible_slots.clear();
  if (tight_slots_.empty() || can_fit_peak_loads(exam)) {
    feasible_slots.assign_range(conflict_free_slots(exam));
    return;
  }
  for (SlotId slot : conflict_free_slots(exam)) {
    if (can_fit_capacity(exam, slot)) {
      feasible_slots.push_back(slot);
    }
  }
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
    if (peak_loads_valid_) {
      SlotLoad& peak = pool_peak_loads_[demand.pool];
      peak.students = std::max(peak.students, load.students);
      peak.min_rooms = std::max(peak.min_rooms, load.min_rooms);
    }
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
    peak_loads_valid_ = false;
    update_slot_tightness(current_slot, demand.pool, previous, load);
  }
  assigned_slots_[exam] = UNASSIGNED_SLOT;
}

}  // namespace cetp::slots
