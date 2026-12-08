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
  const double cooling_rate = params.cooling_rate();
  const double min_temp = params.min_temp();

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
      [&temperature, cooling_rate, min_temp](
          SlotState& state,
          const std::optional<NeighborhoodMove>& move,
          int64_t,
          std::mt19937& random_engine,
          const SearchRun&
      ) -> bool {
        bool accepted = false;
        if (move.has_value() && accept_move(*move, temperature, random_engine)) {
          apply_neighborhood_move(state, *move);
          accepted = true;
        }
        temperature = std::max(min_temp, temperature * cooling_rate);
        return accepted;
      }
  );
}

}  // namespace cetp::slots::simulated_annealing
