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
  double temperature = params.initial_temp();
  const double initial_temp = params.initial_temp();
  const double cooling_rate = params.cooling_rate();
  const double min_temp = params.min_temp();
  const std::optional<int> num_iters = params.num_iters();
  const double log_initial_temp = std::log(initial_temp);
  const double log_temp_span = std::log(min_temp) - log_initial_temp;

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
      [&temperature, log_initial_temp, log_temp_span, cooling_rate, min_temp, num_iters](
          SlotState& state,
          const std::optional<NeighborhoodMove>& move,
          int64_t iteration,
          std::mt19937& random_engine,
          const SearchRun& run
      ) -> bool {
        bool accepted = false;
        if (move.has_value() && accept_move(*move, temperature, random_engine)) {
          apply_neighborhood_move(state, *move);
          accepted = true;
        }
        if (move.has_value()) {
          if (!num_iters.has_value() && run.clock().time_limit().has_value()) {
            const double progress = run.budget_progress(iteration + 1, num_iters);
            const double log_temperature = log_initial_temp + (log_temp_span * progress);
            temperature = std::max(min_temp, std::exp(log_temperature));
          } else {
            temperature = std::max(min_temp, temperature * cooling_rate);
          }
        }
        return accepted;
      }
  );
}

}  // namespace cetp::slots::simulated_annealing
