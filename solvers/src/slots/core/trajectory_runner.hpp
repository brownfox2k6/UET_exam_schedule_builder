#pragma once

#include <concepts>
#include <cstdint>
#include <random>
#include <utility>

#include "domain/problem_data.hpp"
#include "domain/schedule_validation.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/** Shared default polling masks for single-move trajectory improvers (1024-step UI poll). */
inline constexpr PollingOptions DEFAULT_TRAJECTORY_POLLING{
    .clock_check_mask = 255,
    .callback_poll_mask = 1023,
};

/**
 * Validates `schedule`, initializes `SlotEvaluator`/`SlotState`/`NeighborhoodSampler`/`SearchRun`,
 * records the initial `Incumbent`, runs `execute_search(state, sampler, random_engine, run)`, and
 * finalizes the `SlotResult`.
 */
template <
    std::invocable<SlotState&, NeighborhoodSampler&, std::mt19937&, SearchRun&> SearchFunction>
[[nodiscard]] auto run_trajectory_search(
    const ProblemData& problem,
    const Vector<int>& schedule,
    const evaluation::Params& eval_params,
    const SearchBudget& budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback,
    PollingOptions polling,
    SearchFunction&& execute_search
) -> SlotResult {
  validate_schedule(problem, schedule);

  const evaluation::SlotEvaluator evaluator(problem, eval_params);
  SlotState state(evaluator);
  state.load(schedule);
  NeighborhoodSampler sampler(problem);
  std::mt19937 random_engine = make_random_engine(base_seed);
  SearchRun run(evaluator, budget, callback, polling);
  run.record_initial(state);

  std::forward<SearchFunction>(execute_search)(state, sampler, random_engine, run);
  return run.finalize();
}

}  // namespace cetp::slots
