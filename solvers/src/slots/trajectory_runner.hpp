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

/** Loop state passed to `SingleMoveTrajectoryPolicy` hooks (`init`, `step`, `post_step`). */
struct TrajectoryContext {
  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state;
  std::mt19937& random_engine;
  const SearchRun& run;
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)
  int64_t iteration = 0;
};

/** Policy object accepted by `run_single_move_trajectory` (with optional `init(...)`). */
template <typename Policy>
concept SingleMoveTrajectoryPolicy = requires(
    Policy& policy,
    const TrajectoryContext& context,
    const std::optional<NeighborhoodMove>& move,
    bool improved
) {
  { policy.step(context, move) } -> std::convertible_to<bool>;
  { policy.post_step(context, improved) } -> std::convertible_to<bool>;
};

/**
 * Runs a standard single-move trajectory metaheuristic loop: validates stopping conditions, runs
 * optional `policy.init(...)` once before iteration 0, checks budget, samples a neighborhood move,
 * delegates acceptance to `policy.step(...)`, records new incumbents, runs `policy.post_step(...)`
 * (re-recording if the hook perturbs `state`), and advances `SearchRun` telemetry.
 */
template <SingleMoveTrajectoryPolicy Policy>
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
    Policy policy,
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
        const int64_t max_iterations = resolve_optional_limit(num_iters);
        if (max_iterations == 0 || run.check_budget(true)) {
          return;
        }
        TrajectoryContext context{
            .state = state,
            .random_engine = random_engine,
            .run = run,
        };
        if constexpr (requires { policy.init(context); }) {
          policy.init(context);
        }
        for (context.iteration = 0; context.iteration < max_iterations; ++context.iteration) {
          if (context.iteration > 0 && run.check_budget()) {
            break;
          }
          const std::optional<NeighborhoodMove> move =
              sample_neighborhood_move(state, probabilities, random_engine);
          const bool accepted = policy.step(context, move);
          bool improved = accepted && run.record_candidate(state);
          if (policy.post_step(context, improved)) {
            improved = run.record_candidate(state) || improved;
          }
          if (!run.step_iteration(improved)) {
            break;
          }
        }
      }
  );
}

}  // namespace cetp::slots
