#include "slots/constructive/dsatur/dsatur.hpp"

#include <algorithm>
#include <cassert>
#include <climits>
#include <compare>
#include <cstdint>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/constructive/dsatur/params.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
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
  double delta = 0.0;
  SlotId slot = UNASSIGNED_SLOT;
};

[[nodiscard]] auto choose_greedy_slot(
    const SlotState& state,
    ExamId exam,
    std::mt19937& random_engine
) -> std::optional<ScoredSlot> {
  std::optional<ScoredSlot> best;
  int tie_count = 0;

  for (SlotId slot : state.conflict_free_slots(exam)) {
    if (!state.can_fit_capacity(exam, slot)) {
      continue;
    }
    const double delta = state.delta_penalty(exam, slot);
    if (!best.has_value() || delta < best->delta) {
      best = {.delta = delta, .slot = slot};
      tie_count = 1;
    } else if (delta == best->delta) {
      ++tie_count;
      if (random_int(random_engine, 0, tie_count) == 0) {
        best = {.delta = delta, .slot = slot};
      }
    }
  }
  return best;
}

[[nodiscard]] auto choose_rcl_slot(
    const SlotState& state,
    ExamId exam,
    int candidate_list_size,
    std::mt19937& random_engine,
    Vector<ScoredSlot>& scored_slots
) -> std::optional<ScoredSlot> {
  scored_slots.clear();
  for (SlotId slot : state.conflict_free_slots(exam)) {
    if (state.can_fit_capacity(exam, slot)) {
      scored_slots.push_back({.delta = state.delta_penalty(exam, slot), .slot = slot});
    }
  }
  if (scored_slots.empty()) {
    return std::nullopt;
  }

  // Shuffle first and sort strictly by `delta` so equal-cost ties vary uniformly across runs.
  std::ranges::shuffle(scored_slots, random_engine);
  const int pool_size = std::min(candidate_list_size, scored_slots.size());
  std::ranges::stable_sort(scored_slots, {}, &ScoredSlot::delta);
  return scored_slots[random_int(random_engine, 0, pool_size)];
}

[[nodiscard]] auto construct_single_attempt(
    SlotState& state,
    std::mt19937& random_engine,
    int candidate_list_size,
    Vector<ScoredSlot>& scored_slots
) -> bool {
  state.reset();

  for (int step = 0; step < state.problem().num_exams; ++step) {
    const ExamId exam = select_next_exam(state);
    assert(exam != INVALID_EXAM);

    const std::optional<ScoredSlot> chosen =
        candidate_list_size == 1
            ? choose_greedy_slot(state, exam, random_engine)
            : choose_rcl_slot(state, exam, candidate_list_size, random_engine, scored_slots);
    if (!chosen.has_value()) {
      return false;
    }
    state.assign(exam, chosen->slot, chosen->delta);
  }
  return true;
}

}  // namespace

auto select_next_exam(const SlotState& state) -> ExamId {
  // Ordering from van Bulck et al., DOI 10.1007/s10951-023-00799-1, tightened with capacity.
  // Forward-checking dead-end short-circuit: if any unscheduled exam has 0 feasible slots,
  // construction cannot succeed from this state so return it immediately.
  const ProblemData& problem = state.problem();
  ExamId best_exam = INVALID_EXAM;
  int best_feasible = INT_MAX;
  ExamPriority best_key{};
  for (ExamId exam : problem.exams()) {
    if (state.assigned_slot(exam) != UNASSIGNED_SLOT) {
      continue;
    }
    if (state.conflict_free_count(exam) == 0) {
      return exam;
    }
    const int feasible_count = best_exam == INVALID_EXAM
                                   ? state.count_feasible_slots(exam)
                                   : state.count_feasible_slots_capped(exam, best_feasible);
    if (feasible_count == 0) {
      return exam;
    }
    if (feasible_count > best_feasible) {
      continue;
    }
    const ExamPriority key{
        .saturation_degree = -feasible_count,
        .conflict_degree = problem.conflicts_csr[exam].size(),
        .weighted_conflict_degree = problem.weighted_conflict_degrees[exam],
        .student_count = problem.exam_student_counts[exam],
    };
    if (key > best_key) {
      best_exam = exam;
      best_feasible = feasible_count;
      best_key = key;
    }
  }
  return best_exam;
}

auto construct_slots(
    const ProblemData& problem,
    ConstructionParams params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  params.validate_stopping(budget, bool(callback));

  const evaluation::SlotEvaluator evaluator(problem, evaluation_params);
  SlotState state(evaluator);
  std::mt19937 random_engine = make_random_engine(base_seed);
  SearchRun run(budget, callback);

  Vector<ScoredSlot> scored_slots;
  if (params.candidate_list_size() > 1) {
    scored_slots.reserve(problem.num_slots);
  }

  const int64_t retry_limit = resolve_optional_limit(params.max_retries());
  for (int64_t retry = 0; retry < retry_limit; ++retry) {
    if (run.check_budget()) {
      break;
    }
    const bool constructed =
        construct_single_attempt(state, random_engine, params.candidate_list_size(), scored_slots);
    const bool improved = constructed && run.record_candidate(state);
    if (!run.step_iteration(improved) || constructed) {
      break;
    }
  }

  return run.finalize();
}

}  // namespace cetp::slots
