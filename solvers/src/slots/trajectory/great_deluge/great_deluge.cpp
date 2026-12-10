#include "slots/trajectory/great_deluge/great_deluge.hpp"

#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>

#include "domain/problem_data.hpp"
#include "evaluation/params.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/trajectory_runner.hpp"
#include "slots/trajectory/great_deluge/params.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::great_deluge {
namespace {

constexpr double FALLBACK_DECAY_RATE = 0.9995;

[[nodiscard]] auto try_accept_deluge_move(
    SlotState& state,
    const std::optional<NeighborhoodMove>& move,
    double water_level
) -> bool {
  if (!move.has_value()) {
    return false;
  }
  const double candidate_penalty = state.penalty() + move->delta;
  const double tolerance = SearchRun::improvement_tolerance(water_level);
  if (move->delta <= 0.0 || candidate_penalty <= water_level + tolerance) {
    apply_neighborhood_move(state, *move);
    return true;
  }
  return false;
}

void run_great_deluge_loop(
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

  const double initial_level = params.initial_level_factor() * state.penalty();
  if (!std::isfinite(initial_level)) {
    throw std::overflow_error("GD initial water level must be finite");
  }
  const bool has_horizon = params.num_iters().has_value() || run.clock().time_limit().has_value();
  double fallback_water_level = initial_level;

  for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
    if (iteration > 0 && run.check_budget()) {
      break;
    }
    const double water_level =
        has_horizon ? initial_level * (1.0 - run.budget_progress(iteration, params.num_iters()))
                    : fallback_water_level;

    bool improved = false;
    if (const std::optional<NeighborhoodMove> move =
            sampler.sample(state, params.move_probabilities(), random_engine);
        try_accept_deluge_move(state, move, water_level)) {
      improved = run.record_candidate(state);
    }
    if (!has_horizon) {
      fallback_water_level *= FALLBACK_DECAY_RATE;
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
      params.num_iters().has_value(), budget, bool(callback), "GD.num_iters"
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
      ) -> void { run_great_deluge_loop(state, sampler, params, random_engine, run); }
  );
}

}  // namespace cetp::slots::great_deluge
