#pragma once

#include <concepts>
#include <cstdint>
#include <optional>
#include <random>
#include <utility>

#include "slots/core/move_probabilities.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"

namespace cetp::slots {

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

}  // namespace detail

/**
 * Shared single-sample acceptance loop for trajectory improvers (`SimulatedAnnealing`,
 * `GreatDeluge`, `LateAcceptance`).
 *
 * Handles zero-iteration/pre-loop budget guards, neighborhood sampling, consistent
 * `budget_progress(iteration, num_iterations)` horizon indexing, incumbent recording, and callback
 * polling, delegating acceptance/history updates to `make_policy`.
 */
template <std::invocable<SingleSampleInitialState> PolicyFactory>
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
    const bool improved = detail::try_single_sample_move(
        state, sampler, options, iteration, random_engine, run, policy
    );
    if constexpr (requires { policy.after_iteration(); }) {
      policy.after_iteration();
    }
    if (!run.step_iteration(improved)) {
      break;
    }
  }
}

}  // namespace cetp::slots
