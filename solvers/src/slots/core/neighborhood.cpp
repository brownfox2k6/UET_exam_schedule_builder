#include "slots/core/neighborhood.hpp"

#include <algorithm>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/core/move_probabilities.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/random.hpp"

namespace cetp::slots {
namespace {

constexpr int MAX_SWAP_PARTNER_ATTEMPTS = 4;
constexpr int UNSET_INDEX = -1;

}  // namespace

NeighborhoodSampler::NeighborhoodSampler(const ProblemData& problem)
    : in_chain_(problem.num_exams, 0),
      pool_delta_index_(problem.num_room_pools, UNSET_INDEX) {
  transitions_.reserve(problem.num_exams);
  kempe_exams_.reserve(problem.num_exams);
  kempe_destination_slots_.reserve(problem.num_exams);
  touched_pool_deltas_.reserve(problem.num_room_pools);
}

auto NeighborhoodSampler::sample_single_move(const SlotState& state, std::mt19937& random_engine)
    -> std::optional<NeighborhoodMove> {
  const int num_exams = state.problem().num_exams;
  if (num_exams <= 0) {
    return std::nullopt;
  }
  const ExamId exam = random_int(random_engine, 0, num_exams);
  if (state.conflict_free_count(exam) <= 1) {
    return std::nullopt;
  }
  const SlotId new_slot = state.sample_other_conflict_free_slot(exam, random_engine);
  if (!state.can_fit_capacity(exam, new_slot)) {
    return std::nullopt;
  }
  transitions_.clear();
  transitions_.push_back({
      .exam = exam,
      .old_slot = state.assigned_slot(exam),
      .new_slot = new_slot,
  });
  return NeighborhoodMove{
      .transitions = transitions_,
      .delta = state.delta_penalty(exam, new_slot),
  };
}

auto NeighborhoodSampler::can_swap_capacity(const SlotState& state, ExamId exam_1, ExamId exam_2)
    -> bool {
  const SlotId slot_1 = state.assigned_slot(exam_1);
  const SlotId slot_2 = state.assigned_slot(exam_2);
  return for_each_swap_pool_delta(
      state.problem(), exam_1, exam_2, [&](PoolId pool, SlotLoad delta) -> bool {
        return state.fits_load_delta(slot_1, pool, delta)
               && state.fits_load_delta(slot_2, pool, -delta);
      }
  );
}

auto NeighborhoodSampler::can_swap(const SlotState& state, ExamId exam_1, ExamId exam_2) -> bool {
  const SlotId slot_1 = state.assigned_slot(exam_1);
  const SlotId slot_2 = state.assigned_slot(exam_2);
  if (slot_1 == UNASSIGNED_SLOT || slot_2 == UNASSIGNED_SLOT || slot_1 == slot_2) {
    return false;
  }
  if (!state.has_feasible_slot(exam_1, slot_2) || !state.has_feasible_slot(exam_2, slot_1)) {
    return false;
  }

  // Both exams vacate their current slots simultaneously, so a direct conflict between them does
  // not block the swap.
  const int mutual_conflict = state.problem().conflicts_matrix[exam_1, exam_2] > 0 ? 1 : 0;
  const int conflicts_in_slot_1 = state.conflict_count(exam_2, slot_1) - mutual_conflict;
  const int conflicts_in_slot_2 = state.conflict_count(exam_1, slot_2) - mutual_conflict;
  if (conflicts_in_slot_1 != 0 || conflicts_in_slot_2 != 0) {
    return false;
  }

  return can_swap_capacity(state, exam_1, exam_2);
}

auto NeighborhoodSampler::sample_swap_move(const SlotState& state, std::mt19937& random_engine)
    -> std::optional<NeighborhoodMove> {
  const int num_exams = state.problem().num_exams;
  if (num_exams <= 1) {
    return std::nullopt;
  }
  const ExamId exam_1 = random_int(random_engine, 0, num_exams);
  const SlotId slot_1 = state.assigned_slot(exam_1);
  ExamId exam_2 = INVALID_EXAM;
  for (int attempt = 0; attempt < MAX_SWAP_PARTNER_ATTEMPTS; ++attempt) {
    ExamId candidate = random_int(random_engine, 0, num_exams - 1);
    if (candidate >= exam_1) {
      ++candidate;
    }
    if (state.assigned_slot(candidate) != slot_1) {
      exam_2 = candidate;
      break;
    }
  }
  if (exam_2 == INVALID_EXAM || !can_swap(state, exam_1, exam_2)) {
    return std::nullopt;
  }
  const SlotId slot_2 = state.assigned_slot(exam_2);
  transitions_.clear();
  transitions_.push_back({.exam = exam_1, .old_slot = slot_1, .new_slot = slot_2});
  transitions_.push_back({.exam = exam_2, .old_slot = slot_2, .new_slot = slot_1});
  return NeighborhoodMove{
      .transitions = transitions_,
      .delta = state.delta_swap(exam_1, exam_2),
  };
}

auto NeighborhoodSampler::build_kempe_chain(
    const SlotState& state,
    ExamId seed_exam,
    SlotId target_slot
) -> bool {
  const ProblemData& problem = state.problem();
  const SlotId source_slot = state.assigned_slot(seed_exam);

  kempe_exams_.clear();
  kempe_destination_slots_.clear();
  touched_pool_deltas_.clear();

  in_chain_[seed_exam] = 1;
  kempe_exams_.push_back(seed_exam);
  kempe_destination_slots_.push_back(target_slot);

  for (int head = 0; head < kempe_exams_.size(); ++head) {
    const ExamId exam = kempe_exams_[head];
    const SlotId current_slot = state.assigned_slot(exam);
    const SlotId destination_slot = kempe_destination_slots_[head];

    if (!state.has_feasible_slot(exam, destination_slot)) {
      return false;
    }

    const bool moves_to_target = current_slot == source_slot;
    for (const PoolDemand& demand : problem.exam_pool_demands[exam]) {
      const SlotLoad signed_load = moves_to_target ? demand.load : -demand.load;
      const int entry_index = pool_delta_index_[demand.pool];
      if (entry_index == UNSET_INDEX) {
        pool_delta_index_[demand.pool] = touched_pool_deltas_.size();
        touched_pool_deltas_.push_back({.pool = demand.pool, .delta = signed_load});
      } else {
        touched_pool_deltas_[entry_index].delta += signed_load;
      }
    }

    for (ExamId neighbor : problem.conflicts_csr[exam].indices) {
      if (in_chain_[neighbor] == 0 && state.assigned_slot(neighbor) == destination_slot) {
        in_chain_[neighbor] = 1;
        kempe_exams_.push_back(neighbor);
        kempe_destination_slots_.push_back(current_slot);
      }
    }
  }

  return std::ranges::all_of(
      touched_pool_deltas_, [&](const evaluation::PoolLoadDelta& entry) -> bool {
        return state.fits_load_delta(target_slot, entry.pool, entry.delta)
               && state.fits_load_delta(source_slot, entry.pool, -entry.delta);
      }
  );
}

auto NeighborhoodSampler::sample_kempe_move(const SlotState& state, std::mt19937& random_engine)
    -> std::optional<NeighborhoodMove> {
  const ProblemData& problem = state.problem();
  if (problem.num_exams <= 0 || problem.num_slots <= 1) {
    return std::nullopt;
  }
  const ExamId seed_exam = random_int(random_engine, 0, problem.num_exams);
  if (problem.feasible_slots_by_exam[seed_exam].size() <= 1) {
    return std::nullopt;
  }
  const SlotId target_slot = state.sample_other_feasible_slot(seed_exam, random_engine);
  const SlotId source_slot = state.assigned_slot(seed_exam);
  if (source_slot == UNASSIGNED_SLOT || target_slot == source_slot) {
    return std::nullopt;
  }

  const bool feasible = build_kempe_chain(state, seed_exam, target_slot);
  std::optional<NeighborhoodMove> move;
  if (feasible) {
    const double delta = state.delta_symmetric_reassignments({
        .source_slot = source_slot,
        .target_slot = target_slot,
        .exams = kempe_exams_,
        .new_slots = kempe_destination_slots_,
        .in_subset = in_chain_,
        .pool_deltas = touched_pool_deltas_,
    });
    transitions_.clear();
    for (int index = 0; index < kempe_exams_.size(); ++index) {
      const ExamId exam = kempe_exams_[index];
      transitions_.push_back({
          .exam = exam,
          .old_slot = state.assigned_slot(exam),
          .new_slot = kempe_destination_slots_[index],
      });
    }
    move = NeighborhoodMove{.transitions = transitions_, .delta = delta};
  }

  for (ExamId exam : kempe_exams_) {
    in_chain_[exam] = 0;
  }
  for (const evaluation::PoolLoadDelta& entry : touched_pool_deltas_) {
    pool_delta_index_[entry.pool] = UNSET_INDEX;
  }
  return move;
}

auto NeighborhoodSampler::sample(
    const SlotState& state,
    const MoveProbabilities& probabilities,
    std::mt19937& random_engine
) -> std::optional<NeighborhoodMove> {
  const double draw = random_double(random_engine, 0.0, 1.0);
  if (draw < probabilities.weight_1_move
      || (probabilities.weight_kempe == 0.0 && probabilities.weight_2_swap == 0.0)) {
    return sample_single_move(state, random_engine);
  }
  if (draw < probabilities.weight_1_move + probabilities.weight_kempe
      || probabilities.weight_2_swap == 0.0) {
    return sample_kempe_move(state, random_engine);
  }
  return sample_swap_move(state, random_engine);
}

}  // namespace cetp::slots
