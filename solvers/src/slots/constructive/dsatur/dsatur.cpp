#include "slots/constructive/dsatur/dsatur.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#include <ranges>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/constructive/common/constructive_state.hpp"
#include "slots/constructive/dsatur/params.hpp"
#include "slots/core/reservoir_selector.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/tolerance.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::dsatur {
namespace {

struct ScoredSlot {
  double delta = 0.0;
  SlotId slot = UNASSIGNED_SLOT;
};

[[nodiscard]] auto choose_greedy_slot(
    const ConstructiveState& state,
    ExamId exam,
    Span<const SlotId> feasible_slots,
    std::mt19937& random_engine
) -> ScoredSlot {
  assert(!feasible_slots.empty());
  ReservoirMinSelector selector;
  ScoredSlot best;
  for (SlotId slot : feasible_slots) {
    const double delta = state.delta_penalty(exam, slot);
    const double tolerance =
        selector.has_value() ? penalty_tolerance(selector.anchor_score()) : 0.0;
    if (selector.consider(delta, tolerance, random_engine)) {
      best = {.delta = delta, .slot = slot};
    }
  }
  return best;
}

[[nodiscard]] auto choose_candidate_list_slot(
    const ConstructiveState& state,
    ExamId exam,
    Span<const SlotId> feasible_slots,
    int candidate_list_size,
    std::mt19937& random_engine,
    Vector<ScoredSlot>& scored_slots
) -> ScoredSlot {
  assert(!feasible_slots.empty());
  if (candidate_list_size >= feasible_slots.size()) {
    const SlotId chosen_slot = feasible_slots[random_int(random_engine, 0, feasible_slots.size())];
    return {.delta = state.delta_penalty(exam, chosen_slot), .slot = chosen_slot};
  }
  scored_slots.assign_range(feasible_slots | std::views::transform([&](SlotId slot) -> ScoredSlot {
                              return {.delta = state.delta_penalty(exam, slot), .slot = slot};
                            }));

  // Shuffle first and sort strictly by `delta` so equal-cost ties vary uniformly across runs.
  std::ranges::shuffle(scored_slots, random_engine);
  const int candidate_count = std::min(candidate_list_size, scored_slots.size());
  std::ranges::stable_sort(scored_slots, {}, &ScoredSlot::delta);
  return scored_slots[random_int(random_engine, 0, candidate_count)];
}

[[nodiscard]] auto construct_single_attempt(
    ConstructiveState& state,
    std::mt19937& random_engine,
    int candidate_list_size,
    Vector<SlotId>& feasible_slots,
    Vector<ScoredSlot>& scored_slots
) -> bool {
  state.reset();

  for (int step = 0; step < state.problem().exams.count(); ++step) {
    const ExamId exam = state.select_next_exam();
    assert(exam != INVALID_EXAM);

    state.collect_feasible_slots(exam, feasible_slots);
    if (feasible_slots.empty()) {
      return false;
    }
    const ScoredSlot chosen =
        candidate_list_size == 1
            ? choose_greedy_slot(state, exam, feasible_slots, random_engine)
            : choose_candidate_list_slot(
                  state, exam, feasible_slots, candidate_list_size, random_engine, scored_slots
              );
    state.assign(exam, chosen.slot, chosen.delta);
  }
  return true;
}

}  // namespace

auto solve(
    const ProblemData& problem,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  params.validate_stopping(budget, bool(callback));

  const evaluation::SlotEvaluator evaluator(problem, evaluation_params);
  ConstructiveState state(evaluator);
  std::mt19937 random_engine = make_random_engine(base_seed);
  SearchRun search_run(budget, callback);

  Vector<SlotId> feasible_slots;
  feasible_slots.reserve(problem.slots.count());
  Vector<ScoredSlot> scored_slots;
  if (params.candidate_list_size() > 1) {
    scored_slots.reserve(problem.slots.count());
  }

  const int64_t max_retries = resolve_optional_limit(params.max_retries());
  for (int64_t retry = 0; retry < max_retries; ++retry) {
    if (search_run.is_budget_expired()) {
      break;
    }
    const bool constructed = construct_single_attempt(
        state, random_engine, params.candidate_list_size(), feasible_slots, scored_slots
    );
    bool improved = false;
    if (constructed) {
      state.with_finalized_state([&](SlotState& final_state) -> void {
        improved = search_run.try_update_incumbent(final_state);
      });
    }
    if (!search_run.step_iteration(improved) || constructed) {
      break;
    }
  }

  return search_run.finalize();
}

}  // namespace cetp::slots::dsatur
