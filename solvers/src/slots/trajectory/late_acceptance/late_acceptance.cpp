#include "slots/trajectory/late_acceptance/late_acceptance.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "evaluation/params.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/trajectory_runner.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::late_acceptance {
namespace {

void run_late_acceptance_loop(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  const int64_t max_iterations = resolve_optional_limit(params.num_iters());
  if (max_iterations == 0 || run.check_budget(true)) {
    return;
  }

  Vector<double> fitness_history(params.history_length(), state.penalty());
  int64_t valid_steps = 0;

  for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
    if (iteration > 0 && run.check_budget()) {
      break;
    }
    bool improved = false;
    if (const std::optional<NeighborhoodMove> move =
            sampler.sample(state, params.move_probabilities(), random_engine);
        move.has_value()) {
      const int history_index = int(valid_steps % int64_t(params.history_length()));
      ++valid_steps;

      const double threshold = fitness_history[history_index];
      const double tolerance = SearchRun::improvement_tolerance(threshold);
      if (move->delta <= 0.0 || (state.penalty() + move->delta) <= threshold + tolerance) {
        apply_neighborhood_move(state, *move);
        improved = run.record_candidate(state);
      }
      fitness_history[history_index] = std::min(fitness_history[history_index], state.penalty());
    }
    if (!run.step_iteration(improved)) {
      break;
    }
  }
}

}  // namespace

auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  validate_stopping_condition(
      params.num_iters().has_value(), budget, bool(callback), "LAHC.num_iters"
  );
  return run_trajectory_search(
      problem,
      schedule,
      eval_params,
      budget,
      base_seed,
      callback,
      DEFAULT_TRAJECTORY_POLLING,
      [&params](
          SlotState& state,
          NeighborhoodSampler& sampler,
          std::mt19937& random_engine,
          SearchRun& run
      ) -> void { run_late_acceptance_loop(state, sampler, params, random_engine, run); }
  );
}

}  // namespace cetp::slots::late_acceptance
