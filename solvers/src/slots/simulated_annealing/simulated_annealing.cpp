#include "slots/simulated_annealing/simulated_annealing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/simulated_annealing/params.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/trajectory_runner.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::simulated_annealing {
namespace {

constexpr int AUTO_TEMPERATURE_SAMPLES = 64;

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

[[nodiscard]] auto calibrate_initial_temperature(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine
) -> double {
  double positive_delta_sum = 0.0;
  int positive_count = 0;
  for (int sample = 0; sample < AUTO_TEMPERATURE_SAMPLES; ++sample) {
    const std::optional<NeighborhoodMove> move =
        sample_neighborhood_move(state, params.move_probabilities(), random_engine);
    if (move.has_value() && move->delta > 0.0) {
      positive_delta_sum += move->delta;
      ++positive_count;
    }
  }
  if (positive_count == 0) {
    return params.initial_temp();
  }
  const double mean_positive_delta = positive_delta_sum / double(positive_count);
  const double calibrated = -mean_positive_delta / std::log(params.initial_acceptance_prob());
  if (!std::isfinite(calibrated)) {
    return params.initial_temp();
  }
  return std::max(params.min_temp(), calibrated);
}

void run_simulated_annealing_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  const int64_t max_iterations = resolve_optional_limit(params.num_iters());
  if (max_iterations == 0 || run.check_budget(true)) {
    return;
  }

  const double minimum_temperature = params.min_temp();
  const double initial_temperature =
      params.auto_initial_temp() ? calibrate_initial_temperature(state, params, random_engine)
                                 : params.initial_temp();
  const double log_minimum_temperature = std::log(minimum_temperature);
  const bool has_horizon = params.num_iters().has_value() || run.clock().time_limit().has_value();

  double temperature = initial_temperature;
  double segment_start_log_temperature = std::log(initial_temperature);
  double segment_start_progress = 0.0;
  StagnationCounter stagnation(params.reheat_patience());

  for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
    if (iteration > 0 && run.check_budget()) {
      break;
    }
    bool improved = false;
    if (const std::optional<NeighborhoodMove> move =
            sample_neighborhood_move(state, params.move_probabilities(), random_engine);
        move.has_value() && accept_move(*move, temperature, random_engine)) {
      apply_neighborhood_move(state, *move);
      improved = run.record_candidate(state);
    }

    const double progress =
        has_horizon ? run.budget_progress(iteration + 1, params.num_iters()) : 0.0;
    if (stagnation.record(improved)) {
      const double reheated =
          minimum_temperature
          + ((initial_temperature - minimum_temperature) * params.reheat_factor());
      temperature = std::max(temperature, reheated);
      segment_start_log_temperature = std::log(temperature);
      segment_start_progress = progress;
    } else if (params.cooling_rate().has_value()) {
      temperature = std::max(minimum_temperature, temperature * (*params.cooling_rate()));
    } else if (has_horizon) {
      const double local_progress = normalize_segment_progress(progress, segment_start_progress);
      const double log_temperature =
          segment_start_log_temperature
          + ((log_minimum_temperature - segment_start_log_temperature) * local_progress);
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
      params.num_iters().has_value(),
      budget,
      bool(callback),
      "SA.num_iters"
  );
  return run_trajectory_search(
      problem,
      schedule,
      eval_params,
      budget,
      base_seed,
      callback,
      DEFAULT_TRAJECTORY_POLLING,
      [&params](SlotState& state, std::mt19937& random_engine, SearchRun& run) -> void {
        run_simulated_annealing_loop(state, params, random_engine, run);
      }
  );
}

}  // namespace cetp::slots::simulated_annealing
