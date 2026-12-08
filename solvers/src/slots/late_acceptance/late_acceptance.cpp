#include "slots/late_acceptance/late_acceptance.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <random>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/late_acceptance/params.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/trajectory_runner.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::late_acceptance {

auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  const int history_length = params.history_length();
  Vector<double> fitness_history;
  int64_t valid_steps = 0;

  return run_single_move_trajectory(
      problem,
      schedule,
      params.num_iters(),
      params.move_probabilities(),
      eval_params,
      budget,
      base_seed,
      callback,
      "LAHC.num_iters",
      [&fitness_history, &valid_steps, history_length](
          SlotState& state,
          const std::optional<NeighborhoodMove>& move,
          int64_t,
          std::mt19937&,
          const SearchRun&
      ) -> bool {
        if (fitness_history.empty()) {
          fitness_history.assign(history_length, state.penalty());
        }

        if (!move.has_value()) {
          return false;
        }
        const int history_index = int(valid_steps % int64_t(history_length));
        ++valid_steps;

        bool accepted = false;
        const double current_penalty = state.penalty();
        const double candidate_penalty = current_penalty + move->delta;
        const double threshold = fitness_history[history_index];
        const double tolerance = SearchRun::improvement_tolerance(threshold);
        if (move->delta <= 0.0 || candidate_penalty <= threshold + tolerance) {
          apply_neighborhood_move(state, *move);
          accepted = true;
        }

        fitness_history[history_index] = std::min(fitness_history[history_index], state.penalty());
        return accepted;
      }
  );
}

}  // namespace cetp::slots::late_acceptance
