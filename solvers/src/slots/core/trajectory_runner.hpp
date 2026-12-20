#pragma once

#include <concepts>
#include <cstdint>
#include <optional>
#include <random>
#include <utility>

#include "domain/problem_data.hpp"
#include "domain/schedule_validation.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/core/move_probabilities.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/random.hpp"

namespace cetp::slots {

/** Shared default polling masks for single-move trajectory improvers (1024-step UI poll). */
inline constexpr PollingOptions DEFAULT_TRAJECTORY_POLLING{
    .clock_check_mask = 255,
    .callback_poll_mask = 1023,
};

/** Common configuration for single-sample acceptance trajectory improvers (SA, GD, LAHC). */
struct SingleSampleOptions {
  MoveProbabilities move_probabilities;
  std::optional<int> num_iterations;
};

/** Initial state passed to a single-sample acceptance policy factory after pre-loop guards. */
struct SingleSampleInitialState {
  double initial_penalty = 0.0;
  bool has_horizon = false;
};

/** Per-sample evaluation context passed to a single-sample acceptance policy. */
struct AcceptanceStep {
  double current_penalty = 0.0;
  double delta = 0.0;
  double budget_progress = 0.0;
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
    const Schedule& schedule,
    const evaluation::Params& evaluation_params,
    const SearchBudget& budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback,
    PollingOptions polling,
    SearchFunction&& execute_search
) -> SlotResult {
  validate_schedule(problem, schedule);

  const evaluation::SlotEvaluator evaluator(problem, evaluation_params);
  SlotState state(evaluator);
  state.load(schedule);
  NeighborhoodSampler sampler(problem);
  std::mt19937 random_engine = make_random_engine(base_seed);
  SearchRun run(budget, callback, polling);
  run.record_initial(state);

  std::forward<SearchFunction>(execute_search)(state, sampler, random_engine, run);
  return run.finalize();
}

/**
 * Intensifies a pre-validated `SlotState` in place using caller-owned `sampler` (zero setup
 * allocation), leaves `state` at the best incumbent discovered, and returns whether `budget`
 * expired.
 */
template <
    std::invocable<SlotState&, NeighborhoodSampler&, std::mt19937&, SearchRun&> SearchFunction>
[[nodiscard]] auto run_trajectory_search_in_place(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const SearchBudget& budget,
    uint64_t base_seed,
    PollingOptions polling,
    SearchFunction&& execute_search
) -> bool {
  (void)state.recompute_exact_penalty_breakdown();
  std::mt19937 random_engine = make_random_engine(base_seed);
  const SlotProgressCallback no_callback;
  SearchRun run(budget, no_callback, polling);
  run.record_initial(state);

  std::forward<SearchFunction>(execute_search)(state, sampler, random_engine, run);
  if (run.has_incumbent() && state.assigned_slots() != run.best_schedule()) {
    state.load(run.best_schedule());
  }
  return run.stopped_early();
}

namespace detail {

template <typename Policy>
[[nodiscard]] auto evaluate_acceptance(
    Policy& policy,
    const AcceptanceStep& step,
    std::mt19937& random_engine
) -> bool {
  if constexpr (requires { policy.accept(step, random_engine); }) {
    return policy.accept(step, random_engine);
  } else {
    return policy.accept(step);
  }
}

template <typename Policy>
[[nodiscard]] auto try_single_sample_move(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const SingleSampleOptions& options,
    int64_t iteration,
    std::mt19937& random_engine,
    SearchRun& run,
    Policy& policy
) -> bool {
  const std::optional<NeighborhoodMove> move =
      sampler.sample(state, options.move_probabilities, random_engine);
  if (!move.has_value()) {
    return false;
  }
  const AcceptanceStep step{
      .current_penalty = state.penalty(),
      .delta = move->delta,
      .budget_progress = run.budget_progress(iteration, options.num_iterations),
  };
  bool improved = false;
  if (evaluate_acceptance(policy, step, random_engine)) {
    state.apply_reassignments(move->transitions, move->delta);
    improved = run.record_candidate(state);
  }
  if constexpr (requires { policy.after_sample(state.penalty()); }) {
    policy.after_sample(state.penalty());
  }
  return improved;
}

template <typename PolicyFactory>
void run_single_sample_loop(
    SlotState& state,
    NeighborhoodSampler& sampler,
    std::mt19937& random_engine,
    SearchRun& run,
    const SingleSampleOptions& options,
    PolicyFactory&& make_policy
) {
  const int64_t max_iterations = resolve_optional_limit(options.num_iterations);
  if (max_iterations == 0 || run.check_budget(true)) {
    return;
  }

  const bool has_horizon =
      options.num_iterations.has_value() || run.clock().time_limit().has_value();
  auto policy = std::forward<PolicyFactory>(make_policy)(
      SingleSampleInitialState{.initial_penalty = state.penalty(), .has_horizon = has_horizon}
  );

  for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
    if (iteration > 0 && run.check_budget()) {
      break;
    }
    const bool improved =
        try_single_sample_move(state, sampler, options, iteration, random_engine, run, policy);
    if constexpr (requires { policy.after_iteration(); }) {
      policy.after_iteration();
    }
    if (!run.step_iteration(improved)) {
      break;
    }
  }
}

}  // namespace detail

/**
 * Shared single-sample acceptance loop for trajectory improvers (`SimulatedAnnealing`,
 * `GreatDeluge`, `LateAcceptance`).
 *
 * Handles zero-iteration/pre-loop budget guards, neighborhood sampling, consistent
 * `budget_progress(iteration, num_iterations)` horizon indexing, incumbent recording, and callback
 * polling, delegating stopping validation to callers and acceptance/history updates to
 * `make_policy`.
 */
template <std::invocable<SingleSampleInitialState> PolicyFactory>
[[nodiscard]] auto run_single_sample_trajectory(
    const ProblemData& problem,
    const Schedule& schedule,
    const evaluation::Params& evaluation_params,
    const SearchBudget& budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback,
    const SingleSampleOptions& options,
    PolicyFactory&& make_policy
) -> SlotResult {
  return run_trajectory_search(
      problem,
      schedule,
      evaluation_params,
      budget,
      base_seed,
      callback,
      DEFAULT_TRAJECTORY_POLLING,
      [&options, &make_policy](
          SlotState& state,
          NeighborhoodSampler& sampler,
          std::mt19937& random_engine,
          SearchRun& run
      ) -> void {
        detail::run_single_sample_loop(
            state, sampler, random_engine, run, options, std::forward<PolicyFactory>(make_policy)
        );
      }
  );
}

/** In-place counterpart of `run_single_sample_trajectory` reusing `state` and `sampler`. */
template <std::invocable<SingleSampleInitialState> PolicyFactory>
[[nodiscard]] auto run_single_sample_trajectory_in_place(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const SearchBudget& budget,
    uint64_t base_seed,
    const SingleSampleOptions& options,
    PolicyFactory&& make_policy
) -> bool {
  return run_trajectory_search_in_place(
      state,
      sampler,
      budget,
      base_seed,
      DEFAULT_TRAJECTORY_POLLING,
      [&options, &make_policy](
          SlotState& current_state,
          NeighborhoodSampler& current_sampler,
          std::mt19937& random_engine,
          SearchRun& run
      ) -> void {
        detail::run_single_sample_loop(
            current_state,
            current_sampler,
            random_engine,
            run,
            options,
            std::forward<PolicyFactory>(make_policy)
        );
      }
  );
}

}  // namespace cetp::slots
