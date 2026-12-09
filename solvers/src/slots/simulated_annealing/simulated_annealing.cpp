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
constexpr double DEFAULT_FALLBACK_COOLING_RATE = 0.999;

struct CoolingState {
  // NOLINTBEGIN(*-non-private-*)
  double effective_initial_temperature = 0.0;
  double effective_cooling_rate = DEFAULT_FALLBACK_COOLING_RATE;
  double log_minimum_temperature = 0.0;
  double temperature = 0.0;
  double segment_start_log_temperature = 0.0;
  double segment_start_progress = 0.0;
  int64_t stagnation_steps = 0;
  // NOLINTEND(*-non-private-*)
};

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

struct ReheatStep {
  // NOLINTBEGIN(*-non-private-*)
  bool improved = false;
  double time_progress = 0.0;
  int64_t remaining_iterations = 0;
  // NOLINTEND(*-non-private-*)
};

[[nodiscard]] auto resolve_cooling_rate(
    const Params& params,
    double start_temperature,
    int64_t remaining_iterations
) -> double {
  if (params.cooling_rate().has_value()) {
    return *params.cooling_rate();
  }
  const double minimum_temperature = params.min_temp();
  if (remaining_iterations <= 0 || start_temperature <= minimum_temperature) {
    return DEFAULT_FALLBACK_COOLING_RATE;
  }
  const double ratio = minimum_temperature / start_temperature;
  const double derived = std::pow(ratio, 1.0 / double(remaining_iterations));
  return std::isfinite(derived) ? std::clamp(derived, 0.0, 1.0) : DEFAULT_FALLBACK_COOLING_RATE;
}

[[nodiscard]] auto reheat_if_stagnated(
    CoolingState& cooling,
    const Params& params,
    const ReheatStep& step
) -> bool {
  const std::optional<int> reheat_patience = params.reheat_patience();
  if (!reheat_patience.has_value()) {
    return false;
  }
  if (step.improved) {
    cooling.stagnation_steps = 0;
    return false;
  }
  ++cooling.stagnation_steps;
  if (cooling.stagnation_steps < *reheat_patience) {
    return false;
  }
  const double minimum_temperature = params.min_temp();
  const double reheated =
      minimum_temperature
      + ((cooling.effective_initial_temperature - minimum_temperature) * params.reheat_factor());
  cooling.temperature = std::max(cooling.temperature, reheated);
  cooling.segment_start_log_temperature = std::log(cooling.temperature);
  cooling.segment_start_progress = step.time_progress;
  if (!params.cooling_rate().has_value() && step.remaining_iterations > 0) {
    cooling.effective_cooling_rate =
        resolve_cooling_rate(params, cooling.temperature, step.remaining_iterations);
  }
  cooling.stagnation_steps = 0;
  return true;
}

[[nodiscard]] auto compute_time_temperature(
    const CoolingState& cooling,
    double minimum_temperature,
    double current_time_progress
) -> double {
  const double local_progress =
      normalize_segment_progress(current_time_progress, cooling.segment_start_progress);
  const double log_temperature =
      cooling.segment_start_log_temperature
      + ((cooling.log_minimum_temperature - cooling.segment_start_log_temperature)
         * local_progress);
  return std::max(minimum_temperature, std::exp(log_temperature));
}

void update_temperature(
    CoolingState& cooling,
    const Params& params,
    bool has_time_limit,
    double current_time_progress
) {
  const double minimum_temperature = params.min_temp();
  if (!params.cooling_rate().has_value() && !params.num_iters().has_value() && has_time_limit) {
    cooling.temperature =
        compute_time_temperature(cooling, minimum_temperature, current_time_progress);
    return;
  }
  cooling.temperature =
      std::max(minimum_temperature, cooling.temperature * cooling.effective_cooling_rate);
  if (!params.cooling_rate().has_value() && has_time_limit) {
    const double time_temperature =
        compute_time_temperature(cooling, minimum_temperature, current_time_progress);
    cooling.temperature = std::min(cooling.temperature, time_temperature);
  }
}

void run_simulated_annealing_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  const std::optional<int> max_iterations = params.num_iters();
  if ((max_iterations.has_value() && *max_iterations == 0) || run.check_budget(true)) {
    return;
  }

  const double effective_initial_temperature =
      params.auto_initial_temp() ? calibrate_initial_temperature(state, params, random_engine)
                                 : params.initial_temp();
  const int64_t initial_iterations = max_iterations.has_value() ? int64_t(*max_iterations) : 0;
  CoolingState cooling{
      .effective_initial_temperature = effective_initial_temperature,
      .effective_cooling_rate =
          resolve_cooling_rate(params, effective_initial_temperature, initial_iterations),
      .log_minimum_temperature = std::log(params.min_temp()),
      .temperature = effective_initial_temperature,
      .segment_start_log_temperature = std::log(effective_initial_temperature),
  };

  const bool has_time_limit = run.clock().time_limit().has_value();
  const bool uses_time_cooling = !params.cooling_rate().has_value() && has_time_limit;

  for (int64_t iteration = 0; !max_iterations.has_value() || iteration < *max_iterations;
       ++iteration) {
    if (run.check_budget()) {
      break;
    }

    const std::optional<NeighborhoodMove> move =
        sample_neighborhood_move(state, params.move_probabilities(), random_engine);
    bool accepted = false;
    if (move.has_value() && accept_move(*move, cooling.temperature, random_engine)) {
      apply_neighborhood_move(state, *move);
      accepted = true;
    }

    const bool improved = accepted && run.record_candidate(state);
    if (!run.step_iteration(improved)) {
      break;
    }

    const double current_time_progress = uses_time_cooling ? run.time_progress() : 0.0;
    const int64_t remaining_iterations =
        max_iterations.has_value()
            ? std::max<int64_t>(0, int64_t(*max_iterations) - (iteration + 1))
            : 0;
    const ReheatStep reheat_step{
        .improved = improved,
        .time_progress = current_time_progress,
        .remaining_iterations = remaining_iterations,
    };
    if (!reheat_if_stagnated(cooling, params, reheat_step)) {
      update_temperature(cooling, params, has_time_limit, current_time_progress);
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
