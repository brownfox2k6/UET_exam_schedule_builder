#include "slots/trajectory/local_search/local_search.hpp"

#include <cstdint>
#include <optional>
#include <random>

#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/tolerance.hpp"
#include "slots/trajectory/common/neighborhood.hpp"
#include "slots/trajectory/local_search/params.hpp"

namespace cetp::slots::local_search {

void run(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& search_run
) {
  const int64_t max_improvements = resolve_optional_limit(params.max_improvements());
  const int64_t patience = resolve_optional_limit(params.patience());
  int64_t improvements = 0;
  int64_t consecutive_failures = 0;

  while (improvements < max_improvements && consecutive_failures < patience) {
    if (search_run.is_budget_expired()) {
      break;
    }
    const std::optional<NeighborhoodMove> move =
        sampler.sample(state, params.move_weights(), random_engine);
    const double tolerance = penalty_tolerance(state.penalty());
    const bool is_improving_move = move.has_value() && move->delta < -tolerance;
    bool improved = false;
    if (is_improving_move) {
      state.apply(*move);
      improved = search_run.try_update_incumbent(state);
      if (!improved) {
        // Exact penalty verification rejected the drift-affected move; roll back to incumbent.
        search_run.restore_incumbent(state);
      }
    }

    if (improved) {
      consecutive_failures = 0;
      ++improvements;
    } else {
      ++consecutive_failures;
    }

    if (!search_run.step_iteration(improved)) {
      break;
    }
    // Applying and verifying a move is much heavier than a rejected sample, so force a wall-clock
    // check here instead of waiting for the next throttled check interval.
    if (is_improving_move && improvements < max_improvements
        && search_run.is_budget_expired(true)) {
      break;
    }
  }
}

}  // namespace cetp::slots::local_search
