#include "slots/great_deluge/great_deluge.hpp"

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

auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  const std::optional<int> num_iters = params.num_iters();
  const double initial_level_factor = params.initial_level_factor();
  const double final_level_factor = params.final_level_factor();
  const double flexibility = params.flexibility();
  std::optional<double> initial_level;
  double final_level = 0.0;

  return run_single_move_trajectory(
      problem,
      schedule,
      num_iters,
      params.move_probabilities(),
      eval_params,
      budget,
      base_seed,
      callback,
      "GD.num_iters",
      [&initial_level,
       &final_level,
       initial_level_factor,
       final_level_factor,
       flexibility,
       num_iters](
          SlotState& state,
          const std::optional<NeighborhoodMove>& move,
          int64_t iteration,
          std::mt19937&,
          const SearchRun& run
      ) -> bool {
        if (!initial_level.has_value()) {
          const double initial_penalty = state.penalty();
          initial_level = initial_level_factor * initial_penalty;
          final_level = final_level_factor * initial_penalty;
          if (!std::isfinite(*initial_level)) {
            throw std::overflow_error("GD initial water level must be finite");
          }
        }
        if (!move.has_value()) {
          return false;
        }
        const double progress = run.budget_progress(iteration, num_iters);
        const double water_level = *initial_level - ((*initial_level - final_level) * progress);
        const double current_penalty = state.penalty();
        const double candidate_penalty = current_penalty + move->delta;
        const double acceptance_level =
            water_level + (flexibility * (current_penalty - water_level));
        const double tolerance = SearchRun::improvement_tolerance(acceptance_level);
        if (move->delta <= 0.0 || candidate_penalty <= acceptance_level + tolerance) {
          apply_neighborhood_move(state, *move);
          return true;
        }
        return false;
      }
  );
}

}  // namespace cetp::slots::great_deluge
