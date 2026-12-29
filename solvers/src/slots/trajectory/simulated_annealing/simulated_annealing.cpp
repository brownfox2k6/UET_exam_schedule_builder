#include "slots/trajectory/simulated_annealing/simulated_annealing.hpp"

#include <algorithm>
#include <cmath>
#include <random>

#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/common/neighborhood.hpp"
#include "slots/trajectory/common/single_sample_loop.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "utils/random.hpp"

namespace cetp::slots::simulated_annealing {
namespace {

class SimulatedAnnealingPolicy {
public:
  SimulatedAnnealingPolicy(const Params& params, bool has_horizon) noexcept
      : min_temperature_(params.min_temperature()),
        uses_horizon_cooling_(!params.cooling_rate().has_value() && has_horizon),
        cooling_rate_(params.cooling_rate().value_or(Params::DEFAULT_COOLING_RATE)),
        temperature_(params.initial_temperature()) {
    if (uses_horizon_cooling_) {
      log_initial_temperature_ = std::log(params.initial_temperature());
      log_min_temperature_ = std::log(params.min_temperature());
    }
  }

  [[nodiscard]] auto accept(const AcceptanceStep& step, std::mt19937& random_engine) noexcept
      -> bool {
    if (step.delta <= 0.0) {
      return true;
    }
    const double temperature = current_temperature(step.budget_progress);
    return random_double(random_engine, 0.0, 1.0) < std::exp(-step.delta / temperature);
  }

  void after_iteration() noexcept {
    if (!uses_horizon_cooling_) {
      temperature_ = std::max(min_temperature_, temperature_ * cooling_rate_);
    }
  }

private:
  [[nodiscard]] auto current_temperature(double budget_progress) noexcept -> double {
    if (!uses_horizon_cooling_) {
      return temperature_;
    }
    if (budget_progress != last_budget_progress_) {
      last_budget_progress_ = budget_progress;
      const double log_temperature =
          std::lerp(log_initial_temperature_, log_min_temperature_, budget_progress);
      temperature_ = std::max(min_temperature_, std::exp(log_temperature));
    }
    return temperature_;
  }

  double min_temperature_ = 0.0;
  double log_initial_temperature_ = 0.0;
  double log_min_temperature_ = 0.0;
  double last_budget_progress_ = -1.0;
  bool uses_horizon_cooling_ = false;
  double cooling_rate_ = Params::DEFAULT_COOLING_RATE;
  double temperature_ = 0.0;
};

}  // namespace

void run(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& search_run
) {
  const SingleSampleOptions options{
      .move_weights = params.move_weights(),
      .num_iterations = params.num_iterations(),
  };
  run_single_sample_loop(
      state,
      sampler,
      random_engine,
      search_run,
      options,
      [&params](SingleSampleInitialState initial_state) -> SimulatedAnnealingPolicy {
        return {params, initial_state.has_horizon};
      }
  );
}

}  // namespace cetp::slots::simulated_annealing
