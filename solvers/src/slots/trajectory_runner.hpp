#pragma once

#include <concepts>
#include <cstdint>
#include <random>
#include <utility>

#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "problem_data.hpp"
#include "schedule_validation.hpp"
#include "slots/move_probabilities.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/** Shared default polling masks for single-move trajectory improvers (1024-step UI poll). */
inline constexpr PollingOptions DEFAULT_TRAJECTORY_POLLING{
    .clock_check_mask = 255,
    .callback_poll_mask = 1023,
};

/** Reloads the current incumbent (when available) and applies a perturbation burst to `state`. */
inline void restart_from_incumbent(
    SlotState& state,
    const SearchRun& run,
    const MoveProbabilities& probabilities,
    PerturbationOptions options,
    std::mt19937& random_engine
) {
  if (run.has_incumbent()) {
    state.load(run.best_schedule());
  }
  perturb_state(state, probabilities, options, random_engine);
}

/**
 * Validates `schedule`, initializes `SlotEvaluator`/`SlotState`/`SearchRun`, records the initial
 * `Incumbent`, runs `execute_search(state, random_engine, run)`, and finalizes the `SlotResult`.
 */
template <std::invocable<SlotState&, std::mt19937&, SearchRun&> SearchFunction>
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
  std::mt19937 random_engine = make_random_engine(base_seed);
  SearchRun run(evaluator, budget, callback, polling);
  run.record_initial(state);

  std::forward<SearchFunction>(execute_search)(state, random_engine, run);
  return run.finalize();
}

}  // namespace cetp::slots
