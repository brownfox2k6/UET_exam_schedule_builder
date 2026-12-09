#include "slots/great_deluge/great_deluge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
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
constexpr double MIN_REHEAT_MULTIPLIER = 1.05;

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

class DelugePolicy {
public:
  explicit DelugePolicy(const Params& params)
      : params_(params),
        stagnation_(params.reheat_patience()) {}

  void init(const TrajectoryContext& context) {
    const double initial_penalty = context.state.penalty();
    const double initial_level = params_.initial_level_factor() * initial_penalty;
    if (!std::isfinite(initial_level)) {
      throw std::overflow_error("GD initial water level must be finite");
    }
    final_level_ = params_.final_level_factor() * initial_penalty;
    segment_start_level_ = initial_level;
    fallback_water_level_ = initial_level;
  }

  [[nodiscard]] auto step(
      const TrajectoryContext& context,
      const std::optional<NeighborhoodMove>& move
  ) -> bool {
    const bool has_horizon =
        params_.num_iters().has_value() || context.run.clock().time_limit().has_value();
    const double progress =
        has_horizon ? context.run.budget_progress(context.iteration, params_.num_iters()) : 0.0;
    const double water_level = compute_water_level(progress, has_horizon);
    last_water_level_ = water_level;
    last_progress_ = progress;

    const bool accepted =
        try_accept_deluge_move(context.state, move, water_level, params_.flexibility());
    if (!has_horizon) {
      fallback_water_level_ =
          final_level_ + ((fallback_water_level_ - final_level_) * FALLBACK_DECAY_RATE);
    }
    return accepted;
  }

  [[nodiscard]] auto post_step(const TrajectoryContext& context, bool improved) -> bool {
    if (!stagnation_.record(improved)) {
      return false;
    }
    const double reheat_multiplier =
        std::max(params_.initial_level_factor(), MIN_REHEAT_MULTIPLIER);
    const double reheat_level =
        std::max(last_water_level_, context.run.best_penalty() * reheat_multiplier);
    if (std::isfinite(reheat_level)) {
      segment_start_level_ = reheat_level;
      segment_start_progress_ = last_progress_;
      fallback_water_level_ = reheat_level;
    }
    return false;
  }

private:
  const Params& params_;  // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  double final_level_ = 0.0;
  double segment_start_level_ = 0.0;
  double segment_start_progress_ = 0.0;
  double fallback_water_level_ = 0.0;
  double last_water_level_ = 0.0;
  double last_progress_ = 0.0;
  StagnationCounter stagnation_;

  [[nodiscard]] auto compute_water_level(double progress, bool has_horizon) const noexcept
      -> double {
    if (!has_horizon) {
      return fallback_water_level_;
    }
    const double local_progress = normalize_segment_progress(progress, segment_start_progress_);
    const double decay_exponent = params_.decay_exponent();
    const double decay_factor = decay_exponent == 1.0
                                    ? (1.0 - local_progress)
                                    : std::pow(1.0 - local_progress, decay_exponent);
    return final_level_ + ((segment_start_level_ - final_level_) * decay_factor);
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
      "GD.num_iters",
      DelugePolicy(params)
  );
}

}  // namespace cetp::slots::great_deluge
