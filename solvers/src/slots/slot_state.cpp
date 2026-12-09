#include "slots/slot_state.hpp"

#include <algorithm>
#include <cassert>
#include <memory>
#include <optional>

#include "evaluation/slot_evaluator.hpp"
#include "problem_data.hpp"
#include "utils/matrix.hpp"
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

SlotState::KempeScratch::KempeScratch(const ProblemData& problem)
    : in_chain(problem.num_exams, 0),
      pool_deltas(problem.num_room_pools, SlotLoad{}),
      pool_touched(problem.num_room_pools, 0) {
  exams.reserve(problem.num_exams);
  destination_slots.reserve(problem.num_exams);
  touched_pools.reserve(problem.num_room_pools);
}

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

SlotState::~SlotState() = default;
SlotState::SlotState(SlotState&&) noexcept = default;
auto SlotState::operator=(SlotState&&) noexcept -> SlotState& = default;

void SlotState::invalidate_prepared_kempe() noexcept {
  if (kempe_scratch_) {
    kempe_scratch_->prepared = false;
  }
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

  if (delta_table_enabled_) {
    slot_penalties_.fill(0.0);
  }
  penalty_ = 0.0;
  mutation_count_ = 0;
  invalidate_prepared_kempe();
}

void SlotState::load(const Vector<int>& schedule) {
  assert(schedule.size() == problem_->num_exams);
  const bool had_delta_table = delta_table_enabled_;
  delta_table_enabled_ = false;
  reset();
  for (int exam : problem_->exams()) {
    place_exam(exam, schedule[exam]);
  }
  penalty_ = evaluator_->evaluate_schedule(assigned_slots_);
  if (had_delta_table) {
    delta_table_enabled_ = true;
    rebuild_delta_table();
  }
}

void SlotState::enable_delta_table() {
  if (delta_table_enabled_) {
    return;
  }
  slot_penalties_ = Matrix<double>(problem_->num_exams, problem_->num_slots, 0.0);
  delta_table_enabled_ = true;
  rebuild_delta_table();
}

void SlotState::rebuild_delta_table() {
  slot_penalties_.fill(0.0);
  for (int exam : problem_->exams()) {
    const int slot = assigned_slots_[exam];
    if (slot != -1) {
      update_delta_table_for_exam(exam, slot, DeltaDirection::ADD);
    }
  }
}

void SlotState::update_delta_table_for_exam(int exam, int slot, DeltaDirection direction) {
  const double sign = direction == DeltaDirection::ADD ? 1.0 : -1.0;
  const Span<const int> conflict_exams = problem_->conflicts_csr[exam].indices;
  const Span<const double> weights = evaluator_->conflict_weights(exam);
  for (int neighbor_index = 0; neighbor_index < conflict_exams.size(); ++neighbor_index) {
    const int neighbor = conflict_exams[neighbor_index];
    const double signed_weight = sign * weights[neighbor_index];
    for (int candidate_slot : problem_->feasible_slots_by_exam[neighbor]) {
      if (candidate_slot != slot) {
        slot_penalties_[neighbor, candidate_slot] +=
            signed_weight * evaluator_->proximity_penalty(candidate_slot, slot);
      }
    }
  }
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
  invalidate_prepared_kempe();
  place_exam(exam, slot);
  penalty_ += precomputed_delta;
}

auto SlotState::can_fit_capacity(int exam, int slot) const -> bool {
  if (slot_tight_pools_[slot] == 0) {
    return true;
  }
  return std::ranges::all_of(
      problem_->exam_pool_demands[exam],
      [&](const PoolDemand& demand) -> bool {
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

auto SlotState::exam_penalty(int exam) const -> double {
  const int current_slot = assigned_slots_[exam];
  if (current_slot == -1) {
    return 0.0;
  }
  if (delta_table_enabled_) {
    return slot_penalties_[exam, current_slot];
  }
  const Span<const int> conflict_exams = problem_->conflicts_csr[exam].indices;
  const Span<const double> weights = evaluator_->conflict_weights(exam);
  double total = 0.0;
  for (int neighbor_index = 0; neighbor_index < conflict_exams.size(); ++neighbor_index) {
    const int neighbor_slot = assigned_slots_[conflict_exams[neighbor_index]];
    if (neighbor_slot != -1) {
      total += weights[neighbor_index] * evaluator_->proximity_penalty(current_slot, neighbor_slot);
    }
  }
  return total;
}

auto SlotState::delta_penalty(int exam, int new_slot) const -> double {
  if (delta_table_enabled_) {
    const int current_slot = assigned_slots_[exam];
    if (new_slot == current_slot) {
      return 0.0;
    }
    const double current_penalty = current_slot != -1 ? slot_penalties_[exam, current_slot] : 0.0;
    return slot_penalties_[exam, new_slot] - current_penalty;
  }
  return evaluator_->delta_move(assigned_slots_, exam, new_slot);
}

auto SlotState::can_move(int exam, int new_slot) const -> bool {
  const int current_slot = assigned_slots_[exam];
  if (current_slot == -1 || new_slot == current_slot) {
    return false;
  }
  return can_assign(exam, new_slot);
}

void SlotState::apply_move(int exam, int new_slot, double precomputed_delta) {
  assert(can_move(exam, new_slot));
  invalidate_prepared_kempe();
  remove_exam(exam);
  place_exam(exam, new_slot);
  record_penalty_delta(precomputed_delta);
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
  return evaluator_->delta_swap(assigned_slots_, exam_1, exam_2);
}

void SlotState::apply_swap(int exam_1, int exam_2, double precomputed_delta) {
  assert(can_swap(exam_1, exam_2));
  invalidate_prepared_kempe();
  const int slot_1 = assigned_slots_[exam_1];
  const int slot_2 = assigned_slots_[exam_2];
  remove_exam(exam_1);
  remove_exam(exam_2);
  place_exam(exam_1, slot_2);
  place_exam(exam_2, slot_1);
  record_penalty_delta(precomputed_delta);
}

auto SlotState::build_kempe_chain(int seed_exam, int target_slot) -> bool {
  const ProblemData& problem = *problem_;
  const int source_slot = assigned_slots_[seed_exam];
  KempeScratch& scratch = *kempe_scratch_;

  scratch.exams.clear();
  scratch.destination_slots.clear();
  scratch.touched_pools.clear();

  scratch.in_chain[seed_exam] = 1;
  scratch.exams.push_back(seed_exam);
  scratch.destination_slots.push_back(target_slot);

  for (int head = 0; head < scratch.exams.size(); ++head) {
    const int exam = scratch.exams[head];
    const int current_slot = assigned_slots_[exam];
    const int destination_slot = scratch.destination_slots[head];

    if (!available_slots_by_exam_.has_option(exam, destination_slot)) {
      return false;
    }

    const bool moves_to_target = current_slot == source_slot;
    for (const PoolDemand& demand : problem.exam_pool_demands[exam]) {
      const int pool = demand.pool;
      if (scratch.pool_touched[pool] == 0) {
        scratch.pool_touched[pool] = 1;
        scratch.touched_pools.push_back(pool);
      }
      scratch.pool_deltas[pool] += moves_to_target ? demand.load : -demand.load;
    }

    for (int neighbor : problem.conflicts_csr[exam].indices) {
      if (scratch.in_chain[neighbor] == 0 && assigned_slots_[neighbor] == destination_slot) {
        scratch.in_chain[neighbor] = 1;
        scratch.exams.push_back(neighbor);
        scratch.destination_slots.push_back(current_slot);
      }
    }
  }

  return std::ranges::all_of(scratch.touched_pools, [&](int pool) -> bool {
    const SlotLoad delta = scratch.pool_deltas[pool];
    return fits_load_delta(target_slot, pool, delta) && fits_load_delta(source_slot, pool, -delta);
  });
}

auto SlotState::prepare_kempe_chain(int seed_exam, int target_slot) -> std::optional<double> {
  invalidate_prepared_kempe();
  if (seed_exam < 0 || seed_exam >= problem_->num_exams || target_slot < 0
      || target_slot >= problem_->num_slots) {
    return std::nullopt;
  }
  const int source_slot = assigned_slots_[seed_exam];
  if (source_slot == -1 || target_slot == source_slot) {
    return std::nullopt;
  }

  if (!kempe_scratch_) {
    kempe_scratch_ = std::make_unique<KempeScratch>(*problem_);
  }
  KempeScratch& scratch = *kempe_scratch_;

  const bool feasible = build_kempe_chain(seed_exam, target_slot);
  const std::optional<double> delta =
      feasible ? std::optional<double>(evaluator_->delta_symmetric_reassignments(
                     assigned_slots_,
                     {.exams = scratch.exams,
                      .new_slots = scratch.destination_slots,
                      .in_subset = scratch.in_chain}
                 ))
               : std::nullopt;
  scratch.prepared = feasible;

  for (int exam : scratch.exams) {
    scratch.in_chain[exam] = 0;
  }
  for (int pool : scratch.touched_pools) {
    scratch.pool_deltas[pool] = SlotLoad{};
    scratch.pool_touched[pool] = 0;
  }
  return delta;
}

auto SlotState::prepared_kempe_exams() const -> Span<const int> {
  assert(kempe_scratch_ != nullptr && kempe_scratch_->prepared);
  return kempe_scratch_->exams;
}

auto SlotState::prepared_kempe_destination_slots() const -> Span<const int> {
  assert(kempe_scratch_ != nullptr && kempe_scratch_->prepared);
  return kempe_scratch_->destination_slots;
}

void SlotState::copy_prepared_kempe_chain(KempeChain& destination) const {
  assert(kempe_scratch_ != nullptr && kempe_scratch_->prepared);
  const KempeScratch& scratch = *kempe_scratch_;
  destination.exams.assign(scratch.exams.begin(), scratch.exams.end());
  destination.destination_slots.assign(
      scratch.destination_slots.begin(),
      scratch.destination_slots.end()
  );
}

void SlotState::apply_prepared_kempe_chain(double precomputed_delta) {
  assert(kempe_scratch_ != nullptr && kempe_scratch_->prepared);
  commit_kempe_reassignments(
      kempe_scratch_->exams,
      kempe_scratch_->destination_slots,
      precomputed_delta
  );
}

void SlotState::apply_kempe_chain(const KempeChain& chain, double precomputed_delta) {
  commit_kempe_reassignments(chain.exams, chain.destination_slots, precomputed_delta);
}

void SlotState::commit_kempe_reassignments(
    const Vector<int>& exams,
    const Vector<int>& destination_slots,
    double precomputed_delta
) {
  assert(!exams.empty());
  assert(exams.size() == destination_slots.size());
  invalidate_prepared_kempe();
  for (int exam : exams) {
    remove_exam(exam);
  }
  for (int index = 0; index < exams.size(); ++index) {
    place_exam(exams[index], destination_slots[index]);
  }
  record_penalty_delta(precomputed_delta);
}

void SlotState::record_penalty_delta(double delta) {
  penalty_ += delta;
  if (++mutation_count_ == RECOMPUTE_PENALTY_INTERVAL) {
    mutation_count_ = 0;
    penalty_ = evaluator_->evaluate_schedule(assigned_slots_);
    if (delta_table_enabled_) {
      rebuild_delta_table();
    }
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
  if (delta_table_enabled_) {
    update_delta_table_for_exam(exam, slot, DeltaDirection::ADD);
  }
}

void SlotState::remove_exam(int exam) {
  const ProblemData& problem = *problem_;
  assert(exam >= 0 && exam < problem.num_exams);
  const int current_slot = assigned_slots_[exam];
  assert(current_slot >= 0 && current_slot < problem.num_slots);

  if (delta_table_enabled_) {
    update_delta_table_for_exam(exam, current_slot, DeltaDirection::REMOVE);
  }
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
