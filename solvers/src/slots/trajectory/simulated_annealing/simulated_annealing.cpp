#include "slots/trajectory/simulated_annealing/simulated_annealing.hpp"

#include <algorithm>
#include <cmath>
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
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::simulated_annealing {
namespace {

[[nodiscard]] auto accept_move(
    const NeighborhoodMove& move,
    double temperature,
    std::mt19937& random_engine
) -> bool {
  if (move.delta <= 0.0) {
    return true;
  }
  return random_double(random_engine, 0.0, 1.0) < std::exp(-move.delta / temperature);
}

void run_simulated_annealing_loop(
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

  const double initial_temperature = params.initial_temp();
  const double minimum_temperature = params.min_temp();
  const double log_initial_temperature = std::log(initial_temperature);
  const double log_minimum_temperature = std::log(minimum_temperature);
  const bool has_horizon = params.num_iters().has_value() || run.clock().time_limit().has_value();

  double temperature = initial_temperature;

  for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
    if (iteration > 0 && run.check_budget()) {
      break;
    }
    bool improved = false;
    if (const std::optional<NeighborhoodMove> move =
            sampler.sample(state, params.move_probabilities(), random_engine);
        move.has_value() && accept_move(*move, temperature, random_engine)) {
      apply_neighborhood_move(state, *move);
      improved = run.record_candidate(state);
    }

    if (params.cooling_rate().has_value()) {
      temperature = std::max(minimum_temperature, temperature * (*params.cooling_rate()));
    } else if (has_horizon) {
      const double progress = run.budget_progress(iteration + 1, params.num_iters());
      const double log_temperature =
          log_initial_temperature
          + ((log_minimum_temperature - log_initial_temperature) * progress);
      temperature = std::max(minimum_temperature, std::exp(log_temperature));
    } else {
      temperature = std::max(minimum_temperature, temperature * Params::DEFAULT_COOLING_RATE);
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
      params.num_iters().has_value(), budget, bool(callback), "SA.num_iters"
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
      ) -> void { run_simulated_annealing_loop(state, sampler, params, random_engine, run); }
  );
}

}  // namespace cetp::slots::simulated_annealing
