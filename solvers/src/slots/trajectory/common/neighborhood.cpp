#include "slots/trajectory/common/neighborhood.hpp"

#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/common/move_probabilities.hpp"
#include "utils/random.hpp"

namespace cetp::slots {
namespace {

constexpr int MAX_SWAP_PARTNER_ATTEMPTS = 4;

}  // namespace

NeighborhoodSampler::NeighborhoodSampler(const ProblemData& problem)
    : move_scratch_(problem) {
  transitions_.reserve(problem.exams.count());
}

auto NeighborhoodSampler::sample_single_move(const SlotState& state, std::mt19937& random_engine)
    -> std::optional<NeighborhoodMove> {
  const int num_exams = state.problem().exams.count();
  if (num_exams <= 0) {
    return std::nullopt;
  }
  const ExamId exam = random_int(random_engine, 0, num_exams);
  if (state.conflict_free_count(exam) <= 1) {
    return std::nullopt;
  }
  const SlotId new_slot = state.sample_other_conflict_free_slot(exam, random_engine);
  const std::optional<double> delta = state.evaluate_single_move(exam, new_slot);
  if (!delta.has_value()) {
    return std::nullopt;
  }
  transitions_.clear();
  transitions_.push_back({
      .exam = exam,
      .old_slot = state.assigned_slot(exam),
      .new_slot = new_slot,
  });
  return NeighborhoodMove{.transitions = transitions_, .delta = *delta};
}

auto NeighborhoodSampler::sample_swap_move(const SlotState& state, std::mt19937& random_engine)
    -> std::optional<NeighborhoodMove> {
  const int num_exams = state.problem().exams.count();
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
  if (exam_2 == INVALID_EXAM) {
    return std::nullopt;
  }
  const std::optional<double> delta = state.evaluate_swap(exam_1, exam_2, move_scratch_);
  if (!delta.has_value()) {
    return std::nullopt;
  }
  const SlotId slot_2 = state.assigned_slot(exam_2);
  transitions_.clear();
  transitions_.push_back({.exam = exam_1, .old_slot = slot_1, .new_slot = slot_2});
  transitions_.push_back({.exam = exam_2, .old_slot = slot_2, .new_slot = slot_1});
  return NeighborhoodMove{.transitions = transitions_, .delta = *delta};
}

auto NeighborhoodSampler::sample_kempe_move(const SlotState& state, std::mt19937& random_engine)
    -> std::optional<NeighborhoodMove> {
  const ProblemData& problem = state.problem();
  if (problem.exams.count() <= 0 || problem.slots.count() <= 1) {
    return std::nullopt;
  }
  const ExamId seed_exam = random_int(random_engine, 0, problem.exams.count());
  if (problem.exams.feasible_slots[seed_exam].size() <= 1) {
    return std::nullopt;
  }
  const SlotId target_slot = state.sample_other_feasible_slot(seed_exam, random_engine);
  return state.evaluate_kempe_chain(seed_exam, target_slot, move_scratch_, transitions_)
      .transform([this](double delta) -> NeighborhoodMove {
        return {.transitions = transitions_, .delta = delta};
      });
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
