#include "slots/neighborhood.hpp"

#include <optional>
#include <random>

#include "problem_data.hpp"
#include "slots/move_probabilities.hpp"
#include "slots/slot_state.hpp"
#include "utils/random.hpp"

namespace cetp::slots {
namespace {

constexpr int MAX_SWAP_PARTNER_ATTEMPTS = 4;

[[nodiscard]] auto select_exam(
    const SlotState& state,
    double guided_prob,
    std::mt19937& random_engine
) -> int {
  const int num_exams = state.problem().num_exams;
  const int first = random_int(random_engine, 0, num_exams);
  if (guided_prob <= 0.0 || num_exams <= 1
      || random_double(random_engine, 0.0, 1.0) >= guided_prob) {
    return first;
  }
  int second = random_int(random_engine, 0, num_exams - 1);
  if (second >= first) {
    ++second;
  }
  return state.exam_penalty(second) > state.exam_penalty(first) ? second : first;
}

[[nodiscard]] auto sample_single_move(
    SlotState& state,
    double guided_prob,
    std::mt19937& random_engine
) -> std::optional<NeighborhoodMove> {
  if (state.problem().num_exams <= 0) {
    return std::nullopt;
  }
  const int exam = select_exam(state, guided_prob, random_engine);
  if (state.conflict_free_count(exam) <= 1) {
    return std::nullopt;
  }
  const int new_slot = state.sample_other_conflict_free_slot(exam, random_engine);
  if (!state.can_fit_capacity(exam, new_slot)) {
    return std::nullopt;
  }
  return NeighborhoodMove{
      .kind = MoveKind::SINGLE_MOVE,
      .exam_1 = exam,
      .target_slot = new_slot,
      .delta = state.delta_penalty(exam, new_slot),
  };
}

[[nodiscard]] auto sample_swap_move(
    SlotState& state,
    double guided_prob,
    std::mt19937& random_engine
) -> std::optional<NeighborhoodMove> {
  const int num_exams = state.problem().num_exams;
  if (num_exams <= 1) {
    return std::nullopt;
  }
  const int exam_1 = select_exam(state, guided_prob, random_engine);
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
  return NeighborhoodMove{
      .kind = MoveKind::SWAP,
      .exam_1 = exam_1,
      .exam_2 = exam_2,
      .delta = state.delta_swap(exam_1, exam_2),
  };
}

[[nodiscard]] auto sample_kempe_move(
    SlotState& state,
    double guided_prob,
    std::mt19937& random_engine
) -> std::optional<NeighborhoodMove> {
  const ProblemData& problem = state.problem();
  if (problem.num_exams <= 0 || problem.num_slots <= 1) {
    return std::nullopt;
  }
  const int seed_exam = select_exam(state, guided_prob, random_engine);
  if (problem.feasible_slots_by_exam[seed_exam].size() <= 1) {
    return std::nullopt;
  }
  const int target_slot = state.sample_other_feasible_slot(seed_exam, random_engine);
  const std::optional<double> delta = state.prepare_kempe_chain(seed_exam, target_slot);
  if (!delta.has_value()) {
    return std::nullopt;
  }
  return NeighborhoodMove{
      .kind = MoveKind::KEMPE_CHAIN,
      .exam_1 = seed_exam,
      .target_slot = target_slot,
      .delta = *delta,
  };
}

}  // namespace

auto sample_neighborhood_move(
    SlotState& state,
    const MoveProbabilities& probabilities,
    std::mt19937& random_engine
) -> std::optional<NeighborhoodMove> {
  const double draw = random_double(random_engine, 0.0, 1.0);
  if (draw < probabilities.prob_1_move) {
    return sample_single_move(state, probabilities.guided_prob, random_engine);
  }
  if (draw < probabilities.prob_1_move + probabilities.prob_kempe) {
    return sample_kempe_move(state, probabilities.guided_prob, random_engine);
  }
  return sample_swap_move(state, probabilities.guided_prob, random_engine);
}

void apply_neighborhood_move(SlotState& state, const NeighborhoodMove& move) {
  switch (move.kind) {
  case MoveKind::SINGLE_MOVE:
    state.apply_move(move.exam_1, move.target_slot, move.delta);
    return;
  case MoveKind::SWAP:
    state.apply_swap(move.exam_1, move.exam_2, move.delta);
    return;
  case MoveKind::KEMPE_CHAIN:
    state.apply_prepared_kempe_chain(move.delta);
    return;
  }
}

void perturb_state(
    SlotState& state,
    const MoveProbabilities& probabilities,
    PerturbationOptions options,
    std::mt19937& random_engine
) {
  const bool allow_kempe = probabilities.prob_kempe > 0.0;
  const MoveProbabilities kempe_first{
      .prob_1_move = 0.0,
      .prob_kempe = 1.0,
      .guided_prob = probabilities.guided_prob,
  };
  const int kempe_attempt_limit = options.max_attempts / 2;
  int applied = 0;
  for (int attempt = 0; attempt < options.max_attempts && applied < options.target_moves;
       ++attempt) {
    const bool try_kempe = allow_kempe && attempt < kempe_attempt_limit;
    const MoveProbabilities& active_probabilities = try_kempe ? kempe_first : probabilities;
    const std::optional<NeighborhoodMove> move =
        sample_neighborhood_move(state, active_probabilities, random_engine);
    if (move.has_value()) {
      apply_neighborhood_move(state, *move);
      ++applied;
    }
  }
}

}  // namespace cetp::slots
