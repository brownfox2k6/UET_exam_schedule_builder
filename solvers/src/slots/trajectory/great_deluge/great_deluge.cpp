#include "slots/trajectory/great_deluge/great_deluge.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/trajectory_runner.hpp"
#include "slots/trajectory/great_deluge/params.hpp"

namespace cetp::slots::great_deluge {
namespace {

constexpr double FALLBACK_DECAY_RATE = 0.9995;

class GreatDelugePolicy {
public:
  GreatDelugePolicy(const Params& params, SingleSampleInitialState initial_state)
      : initial_level_(params.initial_level_factor() * initial_state.initial_penalty),
        has_horizon_(initial_state.has_horizon),
        fallback_water_level_(initial_level_) {
    if (!std::isfinite(initial_level_)) {
      throw std::overflow_error("GD initial water level must be finite");
    }
  }

  [[nodiscard]] auto accept(const AcceptanceStep& step) const noexcept -> bool {
    const double water_level =
        has_horizon_ ? initial_level_ * (1.0 - step.budget_progress) : fallback_water_level_;
    const double tolerance = SearchRun::improvement_tolerance(water_level);
    return step.delta <= 0.0 || (step.current_penalty + step.delta) <= water_level + tolerance;
  }

  void after_iteration() noexcept {
    if (!has_horizon_) {
      fallback_water_level_ *= FALLBACK_DECAY_RATE;
    }
  }

private:
  double initial_level_ = 0.0;
  bool has_horizon_ = false;
  double fallback_water_level_ = 0.0;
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
      [&params](SingleSampleInitialState initial_state) -> GreatDelugePolicy {
        return {params, initial_state};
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
      [&params](SingleSampleInitialState initial_state) -> GreatDelugePolicy {
        return {params, initial_state};
      }
  );
}

}  // namespace cetp::slots::great_deluge
