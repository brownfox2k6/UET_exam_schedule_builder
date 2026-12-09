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

constexpr int DEFAULT_TRAJECTORY_CLOCK_CHECK_MASK = 255;
constexpr int DEFAULT_TRAJECTORY_CALLBACK_POLL_MASK = 1023;

/** Shared default polling masks for single-move trajectory improvers (1024-step UI poll). */
inline constexpr PollingOptions DEFAULT_TRAJECTORY_POLLING{
    .clock_check_mask = DEFAULT_TRAJECTORY_CLOCK_CHECK_MASK,
    .callback_poll_mask = DEFAULT_TRAJECTORY_CALLBACK_POLL_MASK,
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

/** Post-step hook invoked after `SearchRun::record_candidate(state)` with exact `improved`. */
template <typename PostStepPolicy>
concept SingleMovePostStepPolicy = requires(
    PostStepPolicy& policy,
    SlotState& state,
    int64_t iteration,
    bool improved,
    std::mt19937& random_engine,
    const SearchRun& run
) {
  { policy(state, iteration, improved, random_engine, run) } -> std::convertible_to<bool>;
};

/**
 * Runs a standard single-move trajectory metaheuristic loop: checks budget, samples a
 * neighborhood move, delegates acceptance to `step_policy`, records new best incumbents, runs
 * `post_step_policy` with the exact improvement flag (re-recording if the hook perturbs `state`),
 * and advances `SearchRun` telemetry.
 */
/** Optional initialization hook invoked once before the first trajectory iteration. */
template <typename InitPolicy>
concept SingleMoveInitPolicy =
    std::invocable<InitPolicy&, SlotState&, std::mt19937&, const SearchRun&>;

struct NoOpInitPolicy {
  // NOLINTNEXTLINE(readability-named-parameter)
  void operator()(SlotState&, std::mt19937&, const SearchRun&) const noexcept {}
};

template <
    SingleMoveStepPolicy StepPolicy,
    SingleMovePostStepPolicy PostStepPolicy,
    SingleMoveInitPolicy InitPolicy = NoOpInitPolicy>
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
    StepPolicy step_policy,
    PostStepPolicy post_step_policy,
    InitPolicy init_policy = {},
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
        init_policy(state, random_engine, run);
        for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
          if (iteration > 0 && run.check_budget()) {
            break;
          }
          const std::optional<NeighborhoodMove> move =
              sample_neighborhood_move(state, probabilities, random_engine);
          const bool accepted = step_policy(state, move, iteration, random_engine, run);
          bool improved = accepted && run.record_candidate(state);
          if (post_step_policy(state, iteration, improved, random_engine, run)) {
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
