#include "slots/core/neighborhood.hpp"

#include <algorithm>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "slots/core/move_probabilities.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/random.hpp"

namespace cetp::slots {
namespace {

constexpr int MAX_SWAP_PARTNER_ATTEMPTS = 4;

}  // namespace

NeighborhoodSampler::NeighborhoodSampler(const ProblemData& problem)
    : in_chain_(problem.num_exams, 0),
      pool_deltas_(problem.num_room_pools, SlotLoad{}),
      pool_touched_(problem.num_room_pools, 0) {
  transitions_.reserve(problem.num_exams);
  kempe_exams_.reserve(problem.num_exams);
  kempe_destination_slots_.reserve(problem.num_exams);
  touched_pools_.reserve(problem.num_room_pools);
}

auto NeighborhoodSampler::sample_single_move(const SlotState& state, std::mt19937& random_engine)
    -> std::optional<NeighborhoodMove> {
  const int num_exams = state.problem().num_exams;
  if (num_exams <= 0) {
    return std::nullopt;
  }
  const int exam = random_int(random_engine, 0, num_exams);
  if (state.conflict_free_count(exam) <= 1) {
    return std::nullopt;
  }
  const int new_slot = state.sample_other_conflict_free_slot(exam, random_engine);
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

auto NeighborhoodSampler::sample_swap_move(const SlotState& state, std::mt19937& random_engine)
    -> std::optional<NeighborhoodMove> {
  const int num_exams = state.problem().num_exams;
  if (num_exams <= 1) {
    return std::nullopt;
  }
  const int exam_1 = random_int(random_engine, 0, num_exams);
  const int slot_1 = state.assigned_slot(exam_1);
  int exam_2 = -1;
  for (int attempt = 0; attempt < MAX_SWAP_PARTNER_ATTEMPTS; ++attempt) {
    int candidate = random_int(random_engine, 0, num_exams - 1);
    if (candidate >= exam_1) {
      ++candidate;
    }
    if (state.assigned_slot(candidate) != slot_1) {
      exam_2 = candidate;
      break;
    }
  }
  if (exam_2 == -1 || !state.can_swap(exam_1, exam_2)) {
    return std::nullopt;
  }
  const int slot_2 = state.assigned_slot(exam_2);
  transitions_.clear();
  transitions_.push_back({.exam = exam_1, .old_slot = slot_1, .new_slot = slot_2});
  transitions_.push_back({.exam = exam_2, .old_slot = slot_2, .new_slot = slot_1});
  return NeighborhoodMove{
      .transitions = transitions_,
      .delta = state.delta_swap(exam_1, exam_2),
  };
}

auto NeighborhoodSampler::build_kempe_chain(const SlotState& state, int seed_exam, int target_slot)
    -> bool {
  const ProblemData& problem = state.problem();
  const int source_slot = state.assigned_slot(seed_exam);

  kempe_exams_.clear();
  kempe_destination_slots_.clear();
  touched_pools_.clear();

  in_chain_[seed_exam] = 1;
  kempe_exams_.push_back(seed_exam);
  kempe_destination_slots_.push_back(target_slot);

  for (int head = 0; head < kempe_exams_.size(); ++head) {
    const int exam = kempe_exams_[head];
    const int current_slot = state.assigned_slot(exam);
    const int destination_slot = kempe_destination_slots_[head];

    if (!state.has_feasible_slot(exam, destination_slot)) {
      return false;
    }

    const bool moves_to_target = current_slot == source_slot;
    for (const PoolDemand& demand : problem.exam_pool_demands[exam]) {
      const int pool = demand.pool;
      if (pool_touched_[pool] == 0) {
        pool_touched_[pool] = 1;
        touched_pools_.push_back(pool);
      }
      pool_deltas_[pool] += moves_to_target ? demand.load : -demand.load;
    }

    for (int neighbor : problem.conflicts_csr[exam].indices) {
      if (in_chain_[neighbor] == 0 && state.assigned_slot(neighbor) == destination_slot) {
        in_chain_[neighbor] = 1;
        kempe_exams_.push_back(neighbor);
        kempe_destination_slots_.push_back(current_slot);
      }
    }
  }

  return std::ranges::all_of(touched_pools_, [&](int pool) -> bool {
    const SlotLoad delta = pool_deltas_[pool];
    return state.fits_load_delta(target_slot, pool, delta)
           && state.fits_load_delta(source_slot, pool, -delta);
  });
}

auto NeighborhoodSampler::sample_kempe_move(const SlotState& state, std::mt19937& random_engine)
    -> std::optional<NeighborhoodMove> {
  const ProblemData& problem = state.problem();
  if (problem.num_exams <= 0 || problem.num_slots <= 1) {
    return std::nullopt;
  }
  const int seed_exam = random_int(random_engine, 0, problem.num_exams);
  if (problem.feasible_slots_by_exam[seed_exam].size() <= 1) {
    return std::nullopt;
  }
  const int target_slot = state.sample_other_feasible_slot(seed_exam, random_engine);
  const int source_slot = state.assigned_slot(seed_exam);
  if (source_slot == -1 || target_slot == source_slot) {
    return std::nullopt;
  }

  const bool feasible = build_kempe_chain(state, seed_exam, target_slot);
  std::optional<NeighborhoodMove> move;
  if (feasible) {
    const double delta = state.delta_symmetric_reassignments(
        {
            .exams = kempe_exams_,
            .new_slots = kempe_destination_slots_,
            .in_subset = in_chain_,
        },
        {
            .source_slot = source_slot,
            .target_slot = target_slot,
            .touched_pools = touched_pools_,
            .pool_deltas = pool_deltas_,
        }
    );
    transitions_.clear();
    for (int index = 0; index < kempe_exams_.size(); ++index) {
      const int exam = kempe_exams_[index];
      transitions_.push_back({
          .exam = exam,
          .old_slot = state.assigned_slot(exam),
          .new_slot = kempe_destination_slots_[index],
      });
    }
    move = NeighborhoodMove{.transitions = transitions_, .delta = delta};
  }

  for (int exam : kempe_exams_) {
    in_chain_[exam] = 0;
  }
  for (int pool : touched_pools_) {
    pool_deltas_[pool] = SlotLoad{};
    pool_touched_[pool] = 0;
  }
  return move;
}

auto NeighborhoodSampler::sample(
    const SlotState& state,
    const MoveProbabilities& probabilities,
    std::mt19937& random_engine
) -> std::optional<NeighborhoodMove> {
  const double draw = random_double(random_engine, 0.0, 1.0);
  if (draw < probabilities.prob_1_move) {
    return sample_single_move(state, random_engine);
  }
  if (draw < probabilities.prob_1_move + probabilities.prob_kempe) {
    return sample_kempe_move(state, random_engine);
  }
  return sample_swap_move(state, random_engine);
}

void apply_neighborhood_move(SlotState& state, const NeighborhoodMove& move) {
  state.apply_reassignments(move.transitions, move.delta);
}

}  // namespace cetp::slots
