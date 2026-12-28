#include "slots/trajectory/great_deluge/great_deluge.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/tolerance.hpp"
#include "slots/trajectory/common/neighborhood.hpp"
#include "slots/trajectory/common/single_sample_loop.hpp"
#include "slots/trajectory/great_deluge/params.hpp"

namespace cetp::slots::great_deluge {
namespace {

constexpr double FALLBACK_DECAY_RATE = 0.9995;

class GreatDelugePolicy {
public:
  GreatDelugePolicy(const Params& params, SingleSampleInitialState initial_state)
      : initial_water_level_(params.initial_level_factor() * initial_state.initial_penalty),
        has_horizon_(initial_state.has_horizon),
        fallback_water_level_(initial_water_level_) {
    if (!std::isfinite(initial_water_level_)) {
      throw std::overflow_error("GD initial water level must be finite");
    }
  }

  [[nodiscard]] auto accept(const AcceptanceStep& step) const noexcept -> bool {
    const double water_level =
        has_horizon_ ? initial_water_level_ * (1.0 - step.budget_progress) : fallback_water_level_;
    const double tolerance = penalty_tolerance(water_level);
    return step.delta <= 0.0 || (step.current_penalty + step.delta) <= water_level + tolerance;
  }

  void after_iteration() noexcept {
    if (!has_horizon_) {
      fallback_water_level_ *= FALLBACK_DECAY_RATE;
    }
  }

private:
  double initial_water_level_ = 0.0;
  bool has_horizon_ = false;
  double fallback_water_level_ = 0.0;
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
      [&params](SingleSampleInitialState initial_state) -> GreatDelugePolicy {
        return {params, initial_state};
      }
  );
}

}  // namespace cetp::slots::great_deluge
