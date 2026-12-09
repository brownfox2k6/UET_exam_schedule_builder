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

[[nodiscard]] auto resolve_cooling_rate(
    const Params& params,
    double start_temperature,
    int remaining_iterations
) -> double {
  if (params.cooling_rate().has_value()) {
    return *params.cooling_rate();
  }
  const double minimum_temperature = params.min_temp();
  if (remaining_iterations <= 0 || start_temperature <= minimum_temperature) {
    return Params::DEFAULT_COOLING_RATE;
  }
  const double log_ratio = std::log(minimum_temperature) - std::log(start_temperature);
  const double derived = std::exp(log_ratio / double(remaining_iterations));
  return std::isfinite(derived) ? std::clamp(derived, 0.0, 1.0) : Params::DEFAULT_COOLING_RATE;
}

struct ReheatStep {
  bool improved = false;
  double time_progress = 0.0;
  int remaining_iterations = 0;
};

class AnnealingPolicy {
public:
  explicit AnnealingPolicy(const Params& params)
      : params_(params),
        stagnation_(params.reheat_patience()) {}

  void init(const TrajectoryContext& context) {
    effective_initial_temperature_ =
        params_.auto_initial_temp()
            ? calibrate_initial_temperature(context.state, params_, context.random_engine)
            : params_.initial_temp();
    effective_cooling_rate_ = resolve_cooling_rate(
        params_,
        effective_initial_temperature_,
        params_.num_iters().value_or(0)
    );
    log_minimum_temperature_ = std::log(params_.min_temp());
    temperature_ = effective_initial_temperature_;
    segment_start_log_temperature_ = std::log(effective_initial_temperature_);
    segment_start_progress_ = 0.0;
  }

  [[nodiscard]] auto step(
      const TrajectoryContext& context,
      const std::optional<NeighborhoodMove>& move
  ) const -> bool {
    if (move.has_value() && accept_move(*move, temperature_, context.random_engine)) {
      apply_neighborhood_move(context.state, *move);
      return true;
    }
    return false;
  }

  [[nodiscard]] auto post_step(const TrajectoryContext& context, bool improved) -> bool {
    const bool has_time_limit = context.run.clock().time_limit().has_value();
    const bool uses_time_cooling = !params_.cooling_rate().has_value() && has_time_limit;
    const double current_time_progress = uses_time_cooling ? context.run.time_progress() : 0.0;
    const std::optional<int> max_iterations = params_.num_iters();
    const int remaining_iterations =
        max_iterations.has_value()
            ? int(std::max<int64_t>(0, int64_t(*max_iterations) - (context.iteration + 1)))
            : 0;
    const ReheatStep reheat_step{
        .improved = improved,
        .time_progress = current_time_progress,
        .remaining_iterations = remaining_iterations,
    };
    if (!reheat_if_stagnated(reheat_step)) {
      update_temperature(has_time_limit, current_time_progress);
    }
    return false;
  }

private:
  const Params& params_;  // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  double effective_initial_temperature_ = 0.0;
  double effective_cooling_rate_ = Params::DEFAULT_COOLING_RATE;
  double log_minimum_temperature_ = 0.0;
  double temperature_ = 0.0;
  double segment_start_log_temperature_ = 0.0;
  double segment_start_progress_ = 0.0;
  StagnationCounter stagnation_;

  [[nodiscard]] auto reheat_if_stagnated(const ReheatStep& step) -> bool {
    if (!stagnation_.record(step.improved)) {
      return false;
    }
    const double minimum_temperature = params_.min_temp();
    const double reheated =
        minimum_temperature
        + ((effective_initial_temperature_ - minimum_temperature) * params_.reheat_factor());
    temperature_ = std::max(temperature_, reheated);
    segment_start_log_temperature_ = std::log(temperature_);
    segment_start_progress_ = step.time_progress;
    if (!params_.cooling_rate().has_value() && step.remaining_iterations > 0) {
      effective_cooling_rate_ =
          resolve_cooling_rate(params_, temperature_, step.remaining_iterations);
    }
    return true;
  }

  [[nodiscard]] auto compute_time_temperature(
      double minimum_temperature,
      double current_time_progress
  ) const -> double {
    const double local_progress =
        normalize_segment_progress(current_time_progress, segment_start_progress_);
    const double log_temperature =
        segment_start_log_temperature_
        + ((log_minimum_temperature_ - segment_start_log_temperature_) * local_progress);
    return std::max(minimum_temperature, std::exp(log_temperature));
  }

  void update_temperature(bool has_time_limit, double current_time_progress) {
    const double minimum_temperature = params_.min_temp();
    if (!params_.cooling_rate().has_value() && !params_.num_iters().has_value() && has_time_limit) {
      temperature_ = compute_time_temperature(minimum_temperature, current_time_progress);
      return;
    }
    temperature_ = std::max(minimum_temperature, temperature_ * effective_cooling_rate_);
    if (!params_.cooling_rate().has_value() && has_time_limit) {
      temperature_ =
          std::min(
              temperature_,
              compute_time_temperature(minimum_temperature, current_time_progress)
          );
    }
  }
};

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
  return run_single_move_trajectory(
      problem,
      schedule,
      params.num_iters(),
      params.move_probabilities(),
      eval_params,
      budget,
      base_seed,
      callback,
      "SA.num_iters",
      AnnealingPolicy(params)
  );
}

}  // namespace cetp::slots::simulated_annealing
