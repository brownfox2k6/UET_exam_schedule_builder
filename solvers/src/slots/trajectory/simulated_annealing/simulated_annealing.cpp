#include "slots/trajectory/simulated_annealing/simulated_annealing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/trajectory_runner.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "utils/random.hpp"

namespace cetp::slots::simulated_annealing {
namespace {

class SimulatedAnnealingPolicy {
public:
  SimulatedAnnealingPolicy(const Params& params, bool has_horizon)
      : minimum_temperature_(params.min_temp()),
        log_initial_temperature_(std::log(params.initial_temp())),
        log_minimum_temperature_(std::log(params.min_temp())),
        use_horizon_cooling_(!params.cooling_rate().has_value() && has_horizon),
        decay_rate_(params.cooling_rate().value_or(Params::DEFAULT_COOLING_RATE)),
        temperature_(params.initial_temp()) {}

  [[nodiscard]] auto accept(const AcceptanceStep& step, std::mt19937& random_engine) const -> bool {
    if (step.delta <= 0.0) {
      return true;
    }
    const double temperature = current_temperature(step.budget_progress);
    return random_double(random_engine, 0.0, 1.0) < std::exp(-step.delta / temperature);
  }

  void after_iteration() noexcept {
    if (!use_horizon_cooling_) {
      temperature_ = std::max(minimum_temperature_, temperature_ * decay_rate_);
    }
  }

private:
  [[nodiscard]] auto current_temperature(double budget_progress) const noexcept -> double {
    if (!use_horizon_cooling_) {
      return temperature_;
    }
    const double log_temperature =
        log_initial_temperature_
        + ((log_minimum_temperature_ - log_initial_temperature_) * budget_progress);
    return std::max(minimum_temperature_, std::exp(log_temperature));
  }

  double minimum_temperature_ = 0.0;
  double log_initial_temperature_ = 0.0;
  double log_minimum_temperature_ = 0.0;
  bool use_horizon_cooling_ = false;
  double decay_rate_ = Params::DEFAULT_COOLING_RATE;
  double temperature_ = 0.0;
};

}  // namespace

auto improve(
    const ProblemData& problem,
    const Schedule& schedule,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  params.validate_stopping(budget, bool(callback));
  const SingleSampleOptions options{
      .move_probabilities = params.move_probabilities(),
      .num_iterations = params.num_iterations(),
  };
  return run_single_sample_trajectory(
      problem,
      schedule,
      evaluation_params,
      budget,
      base_seed,
      callback,
      options,
      [&params](SingleSampleInitialState initial_state) -> SimulatedAnnealingPolicy {
        return {params, initial_state.has_horizon};
      }
  );
}

auto improve_in_place(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    SearchBudget budget,
    uint64_t base_seed
) -> bool {
  params.validate_stopping(budget, false);
  const SingleSampleOptions options{
      .move_probabilities = params.move_probabilities(),
      .num_iterations = params.num_iterations(),
  };
  return run_single_sample_trajectory_in_place(
      state,
      sampler,
      budget,
      base_seed,
      options,
      [&params](SingleSampleInitialState initial_state) -> SimulatedAnnealingPolicy {
        return {params, initial_state.has_horizon};
      }
  );
}

}  // namespace cetp::slots::simulated_annealing
