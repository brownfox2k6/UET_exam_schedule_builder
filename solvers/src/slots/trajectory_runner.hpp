#pragma once

#include <concepts>
#include <cstdint>
#include <optional>
#include <random>
#include <string_view>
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
// NOLINTNEXTLINE(*-magic-numbers)
inline constexpr PollingOptions DEFAULT_TRAJECTORY_POLLING{
    .clock_check_mask = 255,
    .callback_poll_mask = 1023,
};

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

/** Policy callable accepted by `run_single_move_trajectory`. */
template <typename StepPolicy>
concept SingleMoveStepPolicy = requires(
    StepPolicy& policy,
    SlotState& state,
    const std::optional<NeighborhoodMove>& move,
    int64_t iteration,
    std::mt19937& random_engine,
    const SearchRun& run
) {
  { policy(state, move, iteration, random_engine, run) } -> std::convertible_to<bool>;
};

/**
 * Runs a standard single-move trajectory metaheuristic loop: checks budget, samples a
 * neighborhood move, delegates acceptance and per-step state updates to `step_policy`, records
 * new best incumbents, and advances `SearchRun` telemetry.
 */
template <SingleMoveStepPolicy StepPolicy>
[[nodiscard]] auto run_single_move_trajectory(
    const ProblemData& problem,
    const Vector<int>& schedule,
    std::optional<int> num_iters,
    const MoveProbabilities& probabilities,
    const evaluation::Params& eval_params,
    const SearchBudget& budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback,
    std::string_view parameter_label,
    StepPolicy&& step_policy,
    PollingOptions polling = DEFAULT_TRAJECTORY_POLLING
) -> SlotResult {
  validate_stopping_condition(num_iters.has_value(), budget, bool(callback), parameter_label);

  return run_trajectory_search(
      problem,
      schedule,
      eval_params,
      budget,
      base_seed,
      callback,
      polling,
      [&](SlotState& state, std::mt19937& random_engine, SearchRun& run) -> void {
        for (int64_t iteration = 0; !num_iters.has_value() || iteration < *num_iters;
             ++iteration) {
          if (run.check_budget()) {
            break;
          }
          const std::optional<NeighborhoodMove> move =
              sample_neighborhood_move(state, probabilities, random_engine);
          const bool accepted = step_policy(state, move, iteration, random_engine, run);
          const bool improved = accepted && run.record_candidate(state);
          if (!run.step_iteration(improved)) {
            break;
          }
        }
      }
  );
}

}  // namespace cetp::slots
