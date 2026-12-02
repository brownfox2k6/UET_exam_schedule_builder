#include "slots/construction.hpp"

#include <algorithm>
#include <cassert>
#include <climits>
#include <compare>
#include <cstdint>
#include <random>

#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "problem_data.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {
namespace {

/** Orders unscheduled exams by remaining feasible slots, conflicts, and enrollment. */
struct ExamPriority {
  // NOLINTBEGIN(*-non-private-*)
  int saturation_degree = INT_MIN;
  int conflict_degree = INT_MIN;
  int weighted_conflict_degree = INT_MIN;
  int student_count = INT_MIN;
  // NOLINTEND(*-non-private-*)

  auto operator<=>(const ExamPriority&) const -> std::strong_ordering = default;
};

struct ScoredSlot {
  // NOLINTBEGIN(*-non-private-*)
  double delta = 0.0;
  int slot = -1;
  // NOLINTEND(*-non-private-*)
};

[[nodiscard]] auto construct_single_attempt(
    SlotState& state,
    std::mt19937& random_engine,
    int candidate_list_size,
    Vector<ScoredSlot>& scored_slots
) -> bool {
  state.reset();
  const int num_exams = state.problem().num_exams;

  for (int step = 0; step < num_exams; ++step) {
    const int exam = select_next_exam(state);
    assert(exam != -1);

    scored_slots.clear();
    for (int slot : state.conflict_free_slots(exam)) {
      if (state.can_fit_capacity(exam, slot)) {
        scored_slots.push_back({.delta = state.delta_penalty(exam, slot), .slot = slot});
      }
    }
    if (scored_slots.empty()) {
      return false;
    }

    // Shuffle first and sort strictly by `delta` so equal-cost ties vary uniformly across runs.
    std::ranges::shuffle(scored_slots, random_engine);
    const int pool_size = std::min(candidate_list_size, scored_slots.size());
    std::ranges::stable_sort(scored_slots, {}, &ScoredSlot::delta);
    const ScoredSlot chosen = scored_slots[random_int(random_engine, 0, pool_size)];
    state.assign(exam, chosen.slot, chosen.delta);
  }
  return true;
}

}  // namespace

auto select_next_exam(const SlotState& state) -> int {
  // Ordering from van Bulck et al., DOI 10.1007/s10951-023-00799-1, tightened with capacity.
  const ProblemData& problem = state.problem();
  int best_exam = -1;
  ExamPriority best_key{};
  for (int exam : problem.exams()) {
    if (state.assigned_slot(exam) != -1) {
      continue;
    }
    const ExamPriority key{
        .saturation_degree = -state.count_feasible_slots(exam),
        .conflict_degree = problem.conflicts_csr[exam].size(),
        .weighted_conflict_degree = problem.weighted_conflict_degrees[exam],
        .student_count = problem.exam_student_counts[exam],
    };
    if (key > best_key) {
      best_exam = exam;
      best_key = key;
    }
  }
  return best_exam;
}

auto construct_feasible_schedule(
    SlotState& state,
    std::mt19937& random_engine,
    const ConstructionParams& params,
    const SearchClock* clock
) -> bool {
  Vector<ScoredSlot> scored_slots;
  scored_slots.reserve(state.problem().num_slots);

  for (int retry = 0; retry < params.max_retries(); ++retry) {
    if (clock != nullptr && clock->is_expired()) {
      break;
    }
    if (construct_single_attempt(
            state,
            random_engine,
            params.candidate_list_size(),
            scored_slots
        )) {
      return true;
    }
  }

  state.reset();
  return false;
}

auto construct_slots(
    const ProblemData& problem,
    ConstructionParams params,
    evaluation::Params eval_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  const evaluation::SlotEvaluator evaluator(problem, eval_params);
  SlotState state(evaluator);
  std::mt19937 random_engine = make_random_engine(base_seed);
  SearchRun run(budget, &callback, &evaluator);

  Vector<ScoredSlot> scored_slots;
  scored_slots.reserve(problem.num_slots);

  for (int retry = 0; retry < params.max_retries(); ++retry) {
    if (run.check_budget()) {
      break;
    }
    const bool constructed =
        construct_single_attempt(state, random_engine, params.candidate_list_size(), scored_slots);
    const bool improved =
        constructed && run.record_candidate(state.assigned_slots(), state.penalty());
    if (!run.step_iteration(improved) || constructed) {
      break;
    }
  }

  return run.finalize();
}

}  // namespace cetp::slots
