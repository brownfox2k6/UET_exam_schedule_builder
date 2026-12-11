#include "slots/core/slot_state.hpp"

#include <algorithm>
#include <cassert>

#include "domain/problem_data.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {
namespace {

auto compute_pool_max_demands(const ProblemData& problem) -> Vector<SlotLoad> {
  Vector<SlotLoad> max_demands(problem.num_room_pools, SlotLoad{});
  for (int exam : problem.exams()) {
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
      assigned_slots_(problem_->num_exams, -1),
      available_slots_by_exam_(problem_->feasible_slots_by_exam, problem_->num_slots),
      slot_loads_(problem_->num_slots, problem_->num_room_pools, SlotLoad{}),
      pool_max_demands_(compute_pool_max_demands(*problem_)),
      slot_tight_pools_(problem_->num_slots, 0) {
  reset();
}

void SlotState::reset() {
  conflicting_exams_count_.fill(0);
  std::ranges::fill(assigned_slots_, -1);
  available_slots_by_exam_.reset();
  slot_loads_.fill(SlotLoad{});

  int base_tight_pools = 0;
  for (int pool = 0; pool < problem_->num_room_pools; ++pool) {
    if (!problem_->pool_limits[pool].accepts(pool_max_demands_[pool])) {
      ++base_tight_pools;
    }
  }
  std::ranges::fill(slot_tight_pools_, base_tight_pools);
  tight_slot_count_ = base_tight_pools > 0 ? problem_->num_slots : 0;

  penalty_ = 0.0;
  mutation_count_ = 0;
}

void SlotState::load(const Vector<int>& schedule) {
  assert(schedule.size() == problem_->num_exams);
  reset();
  for (int exam : problem_->exams()) {
    place_exam(exam, schedule[exam]);
  }
  penalty_ = evaluator_->evaluate_schedule(assigned_slots_);
}

void SlotState::update_slot_tightness(
    int slot,
    int pool,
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
      ++tight_slot_count_;
    }
  } else {
    assert(count > 0);
    if (--count == 0) {
      --tight_slot_count_;
    }
  }
}

void SlotState::assign(int exam, int slot, double precomputed_delta) {
  place_exam(exam, slot);
  penalty_ += precomputed_delta;
}

auto SlotState::can_fit_capacity(int exam, int slot) const -> bool {
  if (slot_tight_pools_[slot] == 0) {
    return true;
  }
  return std::ranges::all_of(
      problem_->exam_pool_demands[exam], [&](const PoolDemand& demand) -> bool {
        return fits_load_delta(slot, demand.pool, demand.load);
      }
  );
}

auto SlotState::can_assign(int exam, int slot) const -> bool {
  return available_slots_by_exam_.is_available(exam, slot) && can_fit_capacity(exam, slot);
}

auto SlotState::count_feasible_slots(int exam) const -> int {
  if (tight_slot_count_ == 0) {
    return conflict_free_count(exam);
  }
  return int(std::ranges::count_if(available_slots_by_exam_[exam], [&](int slot) -> bool {
    return can_fit_capacity(exam, slot);
  }));
}

void SlotState::collect_feasible_slots(int exam, Vector<int>& feasible_slots) const {
  feasible_slots.clear();
  if (tight_slot_count_ == 0) {
    const Span<const int> slots = conflict_free_slots(exam);
    feasible_slots.assign(slots.begin(), slots.end());
    return;
  }
  for (int slot : conflict_free_slots(exam)) {
    if (can_fit_capacity(exam, slot)) {
      feasible_slots.push_back(slot);
    }
  }
}

auto SlotState::pool_load_delta(int slot, int pool, SlotLoad delta) const noexcept -> double {
  const SlotLoad current = slot_loads_[slot, pool];
  return evaluator_->pool_load_penalty(pool, current + delta)
         - evaluator_->pool_load_penalty(pool, current);
}

auto SlotState::delta_penalty(int exam, int new_slot) const -> double {
  double delta = evaluator_->delta_move(assigned_slots_, exam, new_slot);
  const int current_slot = assigned_slots_[exam];
  if (!evaluator_->has_high_load_penalty() || new_slot == current_slot) {
    return delta;
  }
  for (const PoolDemand& demand : problem_->exam_pool_demands[exam]) {
    delta += pool_load_delta(new_slot, demand.pool, demand.load);
    if (current_slot != -1) {
      delta += pool_load_delta(current_slot, demand.pool, -demand.load);
    }
  }
  return delta;
}

auto SlotState::can_swap_capacity(int exam_1, int exam_2) const -> bool {
  const ProblemData& problem = *problem_;
  const int slot_1 = assigned_slots_[exam_1];
  const int slot_2 = assigned_slots_[exam_2];
  const Span<const PoolDemand> demands_1 = problem.exam_pool_demands[exam_1];
  const Span<const PoolDemand> demands_2 = problem.exam_pool_demands[exam_2];
  int index_1 = 0;
  int index_2 = 0;

  while (index_1 < demands_1.size() || index_2 < demands_2.size()) {
    const int pool_1 =
        index_1 < demands_1.size() ? demands_1[index_1].pool : problem.num_room_pools;
    const int pool_2 =
        index_2 < demands_2.size() ? demands_2[index_2].pool : problem.num_room_pools;
    const int pool = std::min(pool_1, pool_2);
    const SlotLoad outgoing_load = pool_1 == pool ? demands_1[index_1++].load : SlotLoad{};
    const SlotLoad incoming_load = pool_2 == pool ? demands_2[index_2++].load : SlotLoad{};
    const SlotLoad delta = incoming_load - outgoing_load;
    if (!fits_load_delta(slot_1, pool, delta) || !fits_load_delta(slot_2, pool, -delta)) {
      return false;
    }
  }
  return true;
}

auto SlotState::can_swap(int exam_1, int exam_2) const -> bool {
  const ProblemData& problem = *problem_;
  const int slot_1 = assigned_slots_[exam_1];
  const int slot_2 = assigned_slots_[exam_2];
  if (slot_1 == -1 || slot_2 == -1 || slot_1 == slot_2) {
    return false;
  }
  if (!available_slots_by_exam_.has_option(exam_1, slot_2)
      || !available_slots_by_exam_.has_option(exam_2, slot_1)) {
    return false;
  }

  // Both exams vacate their current slots simultaneously, so a direct conflict between them does
  // not block the swap.
  const int mutual_conflict = problem.conflicts_matrix[exam_1, exam_2] > 0 ? 1 : 0;
  const int conflicts_in_slot_1 = conflicting_exams_count_[exam_2, slot_1] - mutual_conflict;
  const int conflicts_in_slot_2 = conflicting_exams_count_[exam_1, slot_2] - mutual_conflict;
  if (conflicts_in_slot_1 != 0 || conflicts_in_slot_2 != 0) {
    return false;
  }

  return can_swap_capacity(exam_1, exam_2);
}

auto SlotState::delta_swap(int exam_1, int exam_2) const -> double {
  double delta = evaluator_->delta_swap(assigned_slots_, exam_1, exam_2);
  const int slot_1 = assigned_slots_[exam_1];
  const int slot_2 = assigned_slots_[exam_2];
  if (!evaluator_->has_high_load_penalty() || slot_1 == slot_2) {
    return delta;
  }
  const Span<const PoolDemand> demands_1 = problem_->exam_pool_demands[exam_1];
  const Span<const PoolDemand> demands_2 = problem_->exam_pool_demands[exam_2];
  int index_1 = 0;
  int index_2 = 0;

  while (index_1 < demands_1.size() || index_2 < demands_2.size()) {
    const int pool_1 =
        index_1 < demands_1.size() ? demands_1[index_1].pool : problem_->num_room_pools;
    const int pool_2 =
        index_2 < demands_2.size() ? demands_2[index_2].pool : problem_->num_room_pools;
    const int pool = std::min(pool_1, pool_2);
    const SlotLoad outgoing_load = pool_1 == pool ? demands_1[index_1++].load : SlotLoad{};
    const SlotLoad incoming_load = pool_2 == pool ? demands_2[index_2++].load : SlotLoad{};
    const SlotLoad load_delta = incoming_load - outgoing_load;
    delta += pool_load_delta(slot_1, pool, load_delta);
    delta += pool_load_delta(slot_2, pool, -load_delta);
  }
  return delta;
}

auto SlotState::delta_symmetric_reassignments(evaluation::SymmetricReassignment reassignment) const
    -> double {
  return evaluator_->delta_symmetric_reassignments(assigned_slots_, reassignment);
}

auto SlotState::delta_pool_load_exchange(
    int source_slot,
    int target_slot,
    Span<const int> touched_pools,
    Span<const SlotLoad> pool_deltas
) const -> double {
  if (!evaluator_->has_high_load_penalty() || source_slot == target_slot) {
    return 0.0;
  }
  double delta = 0.0;
  for (int pool : touched_pools) {
    const SlotLoad load_delta = pool_deltas[pool];
    delta += pool_load_delta(target_slot, pool, load_delta);
    delta += pool_load_delta(source_slot, pool, -load_delta);
  }
  return delta;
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

void SlotState::record_penalty_delta(double delta) {
  penalty_ += delta;
  if (++mutation_count_ == RECOMPUTE_PENALTY_INTERVAL) {
    mutation_count_ = 0;
    penalty_ = evaluator_->evaluate_schedule(assigned_slots_);
  }
}

void SlotState::place_exam(int exam, int slot) {
  const ProblemData& problem = *problem_;
  assert(exam >= 0 && exam < problem.num_exams);
  assert(slot >= 0 && slot < problem.num_slots);
  assert(assigned_slots_[exam] == -1 && "Exam must be unassigned");
  assert(can_assign(exam, slot));

  for (int conflict_exam : problem.conflicts_csr[exam].indices) {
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

void SlotState::remove_exam(int exam) {
  const ProblemData& problem = *problem_;
  assert(exam >= 0 && exam < problem.num_exams);
  const int current_slot = assigned_slots_[exam];
  assert(current_slot >= 0 && current_slot < problem.num_slots);

  for (int conflict_exam : problem.conflicts_csr[exam].indices) {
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
  assigned_slots_[exam] = -1;
}

}  // namespace cetp::slots
