#pragma once

#include <concepts>
#include <cstdint>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>

#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/common/move_probabilities.hpp"
#include "slots/trajectory/common/neighborhood.hpp"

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

/**
 * Policy accepted by `run_single_sample_loop`.
 *
 * Required: `accept(const AcceptanceStep&, std::mt19937&)` or `accept(const AcceptanceStep&)`
 * returning a value convertible to `bool`.
 * Optional hooks detected via `requires`:
 * - `after_sample(double current_penalty)`: called after each sampled move is processed
 *   (whether accepted or rejected).
 * - `after_iteration()`: called at the end of each loop iteration, before `step_iteration`.
 */
template <typename Policy>
concept SingleSamplePolicy =
    requires(Policy& policy, const AcceptanceStep& step, std::mt19937& random_engine) {
      { policy.accept(step, random_engine) } -> std::convertible_to<bool>;
    } || requires(Policy& policy, const AcceptanceStep& step) {
      { policy.accept(step) } -> std::convertible_to<bool>;
    };

namespace detail {

template <SingleSamplePolicy Policy>
[[nodiscard]] auto try_single_sample_move(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const SingleSampleOptions& options,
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
      .budget_progress = run.budget_progress(options.num_iterations),
  };
  bool accepted = false;
  if constexpr (requires { policy.accept(step, random_engine); }) {
    accepted = policy.accept(step, random_engine);
  } else {
    accepted = policy.accept(step);
  }
  bool improved = false;
  if (accepted) {
    state.apply(*move);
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
 * `budget_progress(num_iterations)` horizon indexing, incumbent recording, and callback
 * polling, delegating acceptance/history updates to `make_policy`.
 */
template <std::invocable<SingleSampleInitialState> PolicyFactory>
  requires SingleSamplePolicy<std::invoke_result_t<PolicyFactory, SingleSampleInitialState>>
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

  const bool has_horizon = options.num_iterations.has_value() || run.has_time_limit();
  auto policy = std::forward<PolicyFactory>(make_policy)(
      SingleSampleInitialState{.initial_penalty = state.penalty(), .has_horizon = has_horizon}
  );

  for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
    if (iteration > 0 && run.check_budget()) {
      break;
    }
    const bool improved =
        detail::try_single_sample_move(state, sampler, options, random_engine, run, policy);
    if constexpr (requires { policy.after_iteration(); }) {
      policy.after_iteration();
    }
    if (!run.step_iteration(improved)) {
      break;
    }
  }
}

}  // namespace cetp::slots
