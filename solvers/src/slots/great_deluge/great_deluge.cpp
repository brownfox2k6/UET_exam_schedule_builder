#include "slots/great_deluge/great_deluge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/great_deluge/params.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/trajectory_runner.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::great_deluge {
namespace {

constexpr double FALLBACK_DECAY_RATE = 0.9995;
constexpr double MIN_PROGRESS_SPAN = 1e-12;
constexpr double MIN_REHEAT_MULTIPLIER = 1.05;

struct DelugeState {
  // NOLINTBEGIN(*-non-private-*)
  bool initialized = false;
  double initial_level = 0.0;
  double final_level = 0.0;
  double segment_start_level = 0.0;
  double segment_start_progress = 0.0;
  double fallback_water_level = 0.0;
  double best_seen_penalty = 0.0;
  int64_t stagnation_steps = 0;
  // NOLINTEND(*-non-private-*)
};

struct WaterLevelQuery {
  // NOLINTBEGIN(*-non-private-*)
  double progress = 0.0;
  double decay_exponent = 1.0;
  bool has_horizon = true;
  // NOLINTEND(*-non-private-*)
};

struct ReheatUpdate {
  // NOLINTBEGIN(*-non-private-*)
  double new_penalty = 0.0;
  double water_level = 0.0;
  double progress = 0.0;
  bool accepted = false;
  // NOLINTEND(*-non-private-*)
};

void ensure_initialized(DelugeState& deluge, const Params& params, double initial_penalty) {
  if (deluge.initialized) {
    return;
  }
  deluge.initial_level = params.initial_level_factor() * initial_penalty;
  deluge.final_level = params.final_level_factor() * initial_penalty;
  if (!std::isfinite(deluge.initial_level)) {
    throw std::overflow_error("GD initial water level must be finite");
  }
  deluge.segment_start_level = deluge.initial_level;
  deluge.fallback_water_level = deluge.initial_level;
  deluge.best_seen_penalty = initial_penalty;
  deluge.initialized = true;
}

[[nodiscard]] auto compute_water_level(const DelugeState& deluge, WaterLevelQuery query) noexcept
    -> double {
  if (!query.has_horizon) {
    return deluge.fallback_water_level;
  }
  const double remaining_span = std::max(MIN_PROGRESS_SPAN, 1.0 - deluge.segment_start_progress);
  const double local_progress =
      std::clamp((query.progress - deluge.segment_start_progress) / remaining_span, 0.0, 1.0);
  const double decay_factor = query.decay_exponent == 1.0
                                  ? (1.0 - local_progress)
                                  : std::pow(1.0 - local_progress, query.decay_exponent);
  return deluge.final_level + ((deluge.segment_start_level - deluge.final_level) * decay_factor);
}

[[nodiscard]] auto try_accept_deluge_move(
    SlotState& state,
    const std::optional<NeighborhoodMove>& move,
    double water_level,
    double flexibility
) -> bool {
  if (!move.has_value()) {
    return false;
  }
  const double current_penalty = state.penalty();
  const double candidate_penalty = current_penalty + move->delta;
  const double acceptance_level = water_level + (flexibility * (current_penalty - water_level));
  const double tolerance = SearchRun::improvement_tolerance(acceptance_level);
  if (move->delta <= 0.0 || candidate_penalty <= acceptance_level + tolerance) {
    apply_neighborhood_move(state, *move);
    return true;
  }
  return false;
}

void update_deluge_reheat(DelugeState& deluge, const Params& params, ReheatUpdate update) {
  const std::optional<int> reheat_patience = params.reheat_patience();
  if (!reheat_patience.has_value()) {
    return;
  }
  const double tolerance = SearchRun::improvement_tolerance(deluge.best_seen_penalty);
  if (update.accepted && update.new_penalty < (deluge.best_seen_penalty - tolerance)) {
    deluge.best_seen_penalty = update.new_penalty;
    deluge.stagnation_steps = 0;
    return;
  }
  ++deluge.stagnation_steps;
  if (deluge.stagnation_steps < *reheat_patience) {
    return;
  }
  const double reheat_multiplier = std::max(params.initial_level_factor(), MIN_REHEAT_MULTIPLIER);
  const double reheat_level =
      std::max(update.water_level, deluge.best_seen_penalty * reheat_multiplier);
  if (std::isfinite(reheat_level)) {
    deluge.segment_start_level = reheat_level;
    deluge.segment_start_progress = update.progress;
    deluge.fallback_water_level = reheat_level;
  }
  deluge.stagnation_steps = 0;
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
  DelugeState deluge;

  return run_single_move_trajectory(
      problem,
      schedule,
      params.num_iters(),
      params.move_probabilities(),
      eval_params,
      budget,
      base_seed,
      callback,
      "GD.num_iters",
      [&deluge, &params](
          SlotState& state,
          const std::optional<NeighborhoodMove>& move,
          int64_t iteration,
          std::mt19937&,
          const SearchRun& run
      ) -> bool {
        ensure_initialized(deluge, params, state.penalty());
        const bool has_horizon =
            params.num_iters().has_value() || run.clock().time_limit().has_value();
        const double progress =
            has_horizon ? run.budget_progress(iteration, params.num_iters()) : 0.0;
        const double water_level = compute_water_level(
            deluge,
            {.progress = progress,
             .decay_exponent = params.decay_exponent(),
             .has_horizon = has_horizon}
        );

        const bool accepted =
            try_accept_deluge_move(state, move, water_level, params.flexibility());
        if (!has_horizon) {
          deluge.fallback_water_level =
              deluge.final_level
              + ((deluge.fallback_water_level - deluge.final_level) * FALLBACK_DECAY_RATE);
        }
        update_deluge_reheat(
            deluge,
            params,
            {.new_penalty = state.penalty(),
             .water_level = water_level,
             .progress = progress,
             .accepted = accepted}
        );
        return accepted;
      }
  );
}

}  // namespace cetp::slots::great_deluge
