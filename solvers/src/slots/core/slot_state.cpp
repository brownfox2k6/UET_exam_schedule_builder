#include "slots/core/slot_state.hpp"

#include <algorithm>
#include <cassert>
#include <optional>

#include "domain/problem_data.hpp"
#include "domain/room_pool.hpp"
#include "domain/types.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "utils/enumerate.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {
namespace {

auto compute_pool_max_demands(const ProblemData& problem) -> Vector<SlotLoad> {
  Vector<SlotLoad> max_demands(problem.room_pools.count(), SlotLoad{});
  for (ExamId exam : problem.exams.ids()) {
    for (const PoolDemand& demand : problem.exams.pool_demands[exam]) {
      SlotLoad& entry = max_demands[demand.pool];
      entry.min_seats = std::max(entry.min_seats, demand.load.min_seats);
      entry.min_rooms = std::max(entry.min_rooms, demand.load.min_rooms);
    }
  }
  return max_demands;
}

/**
 * Visits each room pool where `incoming_exam` and `outgoing_exam` differ in demand, passing
 * the pool index and net load delta (`incoming - outgoing`). Stops early if `callback` returns
 * `false`.
 */
template <typename Callback>
auto for_each_pool_demand_difference(
    const ProblemData& problem,
    ExamId outgoing_exam,
    ExamId incoming_exam,
    Callback callback
) -> bool {
  const Span<const PoolDemand> outgoing_demands = problem.exams.pool_demands[outgoing_exam];
  const Span<const PoolDemand> incoming_demands = problem.exams.pool_demands[incoming_exam];
  int outgoing_index = 0;
  int incoming_index = 0;

  while (outgoing_index < outgoing_demands.size() || incoming_index < incoming_demands.size()) {
    const PoolId outgoing_pool = outgoing_index < outgoing_demands.size()
                                     ? outgoing_demands[outgoing_index].pool
                                     : problem.room_pools.count();
    const PoolId incoming_pool = incoming_index < incoming_demands.size()
                                     ? incoming_demands[incoming_index].pool
                                     : problem.room_pools.count();
    const PoolId pool = std::min(outgoing_pool, incoming_pool);
    const SlotLoad outgoing_load =
        outgoing_pool == pool ? outgoing_demands[outgoing_index++].load : SlotLoad{};
    const SlotLoad incoming_load =
        incoming_pool == pool ? incoming_demands[incoming_index++].load : SlotLoad{};
    if (incoming_load == outgoing_load) {
      continue;
    }
    if (!callback(pool, incoming_load - outgoing_load)) {
      return false;
    }
  }
  return true;
}

}  // namespace

MoveScratch::MoveScratch(const ProblemData& problem)
    : in_chain_(problem.exams.count(), 0),
      pool_delta_index_(problem.room_pools.count(), UNSET_INDEX) {
  exams_.reserve(problem.exams.count());
  new_slots_.reserve(problem.exams.count());
  touched_pool_deltas_.reserve(problem.room_pools.count());
}

SlotState::SlotState(const evaluation::SlotEvaluator& evaluator)
    : problem_(evaluator.problem()),
      evaluator_(&evaluator),
      conflicting_exam_counts_(problem_->exams.count(), problem_->slots.count(), 0),
      assigned_slots_(problem_->exams.count(), UNASSIGNED_SLOT),
      conflict_free_slots_(problem_->exams.eligible_slots, problem_->slots.count()),
      slot_loads_(problem_->slots.count(), problem_->room_pools.count(), SlotLoad{}),
      pool_max_demands_(compute_pool_max_demands(*problem_)),
      slot_tight_pool_counts_(problem_->slots.count(), 0) {
  base_tight_pool_count_ =
      int(std::ranges::count_if(problem_->room_pools.ids(), [this](PoolId pool) -> bool {
        return !problem_->room_pools.limits[pool].accepts(pool_max_demands_[pool]);
      }));
  reset();
}

void SlotState::reset() noexcept {
  conflicting_exam_counts_.fill(0);
  std::ranges::fill(assigned_slots_, UNASSIGNED_SLOT);
  conflict_free_slots_.reset();
  slot_loads_.fill(SlotLoad{});
  std::ranges::fill(slot_tight_pool_counts_, base_tight_pool_count_);

  penalty_ = 0.0;
  mutation_count_ = 0;
}

void SlotState::load(ScheduleView schedule) noexcept {
  assert(schedule.size() == problem_->exams.count());
  reset();
  for (ExamId exam : problem_->exams.ids()) {
    place_exam(exam, schedule[exam]);
  }
  recompute_exact_penalty();
}

void SlotState::update_slot_tightness(
    SlotId slot,
    PoolId pool,
    SlotLoad previous_load,
    SlotLoad new_load
) noexcept {
  const CapacityLimit limit = problem_->room_pools.limits[pool];
  const SlotLoad max_demand = pool_max_demands_[pool];
  const bool was_tight = !limit.accepts(previous_load + max_demand);
  const bool is_tight = !limit.accepts(new_load + max_demand);
  if (was_tight != is_tight) {
    slot_tight_pool_counts_[slot] += is_tight ? 1 : -1;
    assert(slot_tight_pool_counts_[slot] >= 0);
  }
}

void SlotState::assign(ExamId exam, SlotId slot, double precomputed_delta) noexcept {
  place_exam(exam, slot);
  penalty_ += precomputed_delta;
}

auto SlotState::can_fit_capacity(ExamId exam, SlotId slot) const noexcept -> bool {
  if (slot_tight_pool_counts_[slot] == 0) {
    return true;
  }
  return std::ranges::all_of(
      problem_->exams.pool_demands[exam], [&](const PoolDemand& demand) -> bool {
        return can_fit_load_delta(slot, demand.pool, demand.load);
      }
  );
}

auto SlotState::can_assign(ExamId exam, SlotId slot) const noexcept -> bool {
  return is_conflict_free(exam, slot) && can_fit_capacity(exam, slot);
}

auto SlotState::delta_penalty(ExamId exam, SlotId new_slot) const noexcept -> double {
  return evaluator_->delta_move(schedule_view(), exam, new_slot);
}

auto SlotState::delta_high_load_penalty(ExamId exam, SlotId new_slot) const noexcept -> double {
  return evaluator_->delta_high_load_move(schedule_view(), exam, new_slot);
}

auto SlotState::evaluate_single_move(ExamId exam, SlotId new_slot) const noexcept
    -> std::optional<double> {
  assert(assigned_slots_[exam] != UNASSIGNED_SLOT);
  assert(is_conflict_free(exam, new_slot));
  if (!can_fit_capacity(exam, new_slot)) {
    return std::nullopt;
  }
  return delta_penalty(exam, new_slot);
}

auto SlotState::evaluate_swap(ExamId exam_1, ExamId exam_2, MoveScratch& scratch) const
    -> std::optional<double> {
  const SlotId slot_1 = assigned_slots_[exam_1];
  const SlotId slot_2 = assigned_slots_[exam_2];
  assert(slot_1 != UNASSIGNED_SLOT && slot_2 != UNASSIGNED_SLOT);
  assert(slot_1 != slot_2);
  if (!conflict_free_slots_.has_option(exam_1, slot_2)
      || !conflict_free_slots_.has_option(exam_2, slot_1)) {
    return std::nullopt;
  }

  // Both exams vacate their current slots simultaneously, so a direct conflict between them does
  // not block the swap.
  const int mutual_conflict = problem_->conflicts.has(exam_1, exam_2) ? 1 : 0;
  const int conflicts_in_slot_1 = conflicting_exam_counts_[exam_2, slot_1] - mutual_conflict;
  const int conflicts_in_slot_2 = conflicting_exam_counts_[exam_1, slot_2] - mutual_conflict;
  if (conflicts_in_slot_1 != 0 || conflicts_in_slot_2 != 0) {
    return std::nullopt;
  }

  const bool should_check_capacity =
      slot_tight_pool_counts_[slot_1] != 0 || slot_tight_pool_counts_[slot_2] != 0;
  const bool should_record_deltas = evaluator_->has_high_load_penalty();
  scratch.touched_pool_deltas_.clear();
  if (should_check_capacity || should_record_deltas) {
    const bool is_feasible = for_each_pool_demand_difference(
        *problem_, exam_1, exam_2, [&](PoolId pool, SlotLoad delta) -> bool {
          if (should_check_capacity
              && (!can_fit_load_delta(slot_1, pool, delta)
                  || !can_fit_load_delta(slot_2, pool, -delta))) {
            return false;
          }
          if (should_record_deltas) {
            scratch.touched_pool_deltas_.push_back({.pool = pool, .delta = delta});
          }
          return true;
        }
    );
    if (!is_feasible) {
      return std::nullopt;
    }
  }

  return evaluator_->delta_swap(schedule_view(), exam_1, exam_2, scratch.touched_pool_deltas_);
}

void SlotState::accumulate_pool_deltas(
    ExamId exam,
    bool moves_to_target,
    MoveScratch& scratch
) const {
  for (const PoolDemand& demand : problem_->exams.pool_demands[exam]) {
    const SlotLoad signed_load = moves_to_target ? demand.load : -demand.load;
    if (const int entry_index = scratch.pool_delta_index_[demand.pool];
        entry_index == MoveScratch::UNSET_INDEX) {
      scratch.pool_delta_index_[demand.pool] = scratch.touched_pool_deltas_.size();
      scratch.touched_pool_deltas_.push_back({.pool = demand.pool, .delta = signed_load});
    } else {
      scratch.touched_pool_deltas_[entry_index].delta += signed_load;
    }
  }
}

auto SlotState::build_kempe_chain(ExamId seed_exam, SlotId target_slot, MoveScratch& scratch) const
    -> bool {
  const SlotId source_slot = assigned_slots_[seed_exam];

  scratch.exams_.clear();
  scratch.new_slots_.clear();
  scratch.touched_pool_deltas_.clear();

  scratch.in_chain_[seed_exam] = 1;
  scratch.exams_.push_back(seed_exam);
  scratch.new_slots_.push_back(target_slot);

  for (int head = 0; head < scratch.exams_.size(); ++head) {
    const ExamId exam = scratch.exams_[head];
    const SlotId current_slot = assigned_slots_[exam];
    const SlotId new_slot = scratch.new_slots_[head];

    if (!conflict_free_slots_.has_option(exam, new_slot)) {
      return false;
    }

    accumulate_pool_deltas(exam, current_slot == source_slot, scratch);

    for (ExamId neighbor_exam : problem_->conflicts.neighbors(exam)) {
      if (scratch.in_chain_[neighbor_exam] == 0 && assigned_slots_[neighbor_exam] == new_slot) {
        scratch.in_chain_[neighbor_exam] = 1;
        scratch.exams_.push_back(neighbor_exam);
        scratch.new_slots_.push_back(current_slot);
      }
    }
  }

  return std::ranges::all_of(scratch.touched_pool_deltas_, [&](const PoolLoadDelta& entry) -> bool {
    return can_fit_load_delta(target_slot, entry.pool, entry.delta)
           && can_fit_load_delta(source_slot, entry.pool, -entry.delta);
  });
}

auto SlotState::evaluate_kempe_chain(
    ExamId seed_exam,
    SlotId target_slot,
    MoveScratch& scratch,
    Vector<ExamTransition>& transitions
) const -> std::optional<double> {
  const SlotId source_slot = assigned_slots_[seed_exam];
  assert(source_slot != UNASSIGNED_SLOT && target_slot != source_slot);

  std::optional<double> delta;
  if (build_kempe_chain(seed_exam, target_slot, scratch)) {
    delta = evaluator_->delta_symmetric_reassignment(
        schedule_view(),
        {
            .source_slot = source_slot,
            .target_slot = target_slot,
            .exams = scratch.exams_,
            .new_slots = scratch.new_slots_,
            .is_in_subset = scratch.in_chain_,
            .pool_deltas = scratch.touched_pool_deltas_,
        }
    );
    transitions.clear();
    for (const auto [index, exam] : enumerate(scratch.exams_)) {
      transitions.push_back({
          .exam = exam,
          .old_slot = assigned_slots_[exam],
          .new_slot = scratch.new_slots_[index],
      });
    }
  }

  for (ExamId exam : scratch.exams_) {
    scratch.in_chain_[exam] = 0;
  }
  for (const PoolLoadDelta& entry : scratch.touched_pool_deltas_) {
    scratch.pool_delta_index_[entry.pool] = MoveScratch::UNSET_INDEX;
  }
  return delta;
}

void SlotState::apply(const NeighborhoodMove& move) noexcept {
  assert(!move.transitions.empty());
  for (const ExamTransition& transition : move.transitions) {
    assert(assigned_slots_[transition.exam] == transition.old_slot);
    remove_exam(transition.exam);
  }
  for (const ExamTransition& transition : move.transitions) {
    place_exam(transition.exam, transition.new_slot);
  }
  record_penalty_delta(move.delta);
}

auto SlotState::recompute_exact_penalty_breakdown() noexcept -> evaluation::PenaltyBreakdown {
  mutation_count_ = 0;
  const evaluation::PenaltyBreakdown breakdown =
      evaluator_->evaluate_schedule_breakdown(schedule_view());
  penalty_ = breakdown.total();
  return breakdown;
}

auto SlotState::recompute_exact_penalty() noexcept -> double {
  return recompute_exact_penalty_breakdown().total();
}

void SlotState::record_penalty_delta(double delta) noexcept {
  penalty_ += delta;
  if (++mutation_count_ >= RECOMPUTE_PENALTY_INTERVAL) {
    recompute_exact_penalty();
  }
}

void SlotState::place_exam(ExamId exam, SlotId slot) noexcept {
  assert(assigned_slots_[exam] == UNASSIGNED_SLOT);
  assert(can_assign(exam, slot));

  for (ExamId neighbor_exam : problem_->conflicts.neighbors(exam)) {
    int& count = conflicting_exam_counts_[neighbor_exam, slot];
    if (count++ == 0 && conflict_free_slots_.has_option(neighbor_exam, slot)) {
      conflict_free_slots_.remove(neighbor_exam, slot);
    }
  }
  for (const PoolDemand& demand : problem_->exams.pool_demands[exam]) {
    SlotLoad& load = slot_loads_[slot, demand.pool];
    const SlotLoad previous = load;
    load += demand.load;
    update_slot_tightness(slot, demand.pool, previous, load);
  }
  assigned_slots_[exam] = slot;
}

void SlotState::remove_exam(ExamId exam) noexcept {
  const SlotId current_slot = assigned_slots_[exam];
  assert(current_slot != UNASSIGNED_SLOT);

  for (ExamId neighbor_exam : problem_->conflicts.neighbors(exam)) {
    int& count = conflicting_exam_counts_[neighbor_exam, current_slot];
    assert(count > 0);
    if (--count == 0 && conflict_free_slots_.has_option(neighbor_exam, current_slot)) {
      conflict_free_slots_.restore(neighbor_exam, current_slot);
    }
  }
  for (const PoolDemand& demand : problem_->exams.pool_demands[exam]) {
    SlotLoad& load = slot_loads_[current_slot, demand.pool];
    const SlotLoad previous = load;
    load -= demand.load;
    assert(load.min_seats >= 0 && load.min_rooms >= 0);
    update_slot_tightness(current_slot, demand.pool, previous, load);
  }
  assigned_slots_[exam] = UNASSIGNED_SLOT;
}

}  // namespace cetp::slots
