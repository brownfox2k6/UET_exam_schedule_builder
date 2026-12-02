#include "slots/local_search/local_search.hpp"

#include <cstdint>
#include <optional>
#include <random>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/local_search/params.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/trajectory_runner.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::local_search {
namespace {

constexpr double EPSILON = SearchRun::MIN_IMPROVEMENT;
constexpr int CLOCK_CHECK_MASK = 255;
constexpr int CALLBACK_POLL_MASK = 1023;

void run_local_search_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  int improvements = 0;
  int consecutive_failures = 0;

  while (improvements < params.max_improvements() && consecutive_failures < params.patience()) {
    if (run.check_budget()) {
      break;
    }

    const std::optional<NeighborhoodMove> move =
        sample_neighborhood_move(state, params.move_probabilities(), random_engine);
    if (move.has_value() && move->delta < -EPSILON) {
      apply_neighborhood_move(state, *move);
      consecutive_failures = 0;
      ++improvements;
      const bool improved = run.record_candidate(state);
      if (!run.step_iteration(improved)) {
        break;
      }
      if (improvements < params.max_improvements() && run.check_budget(true)) {
        break;
      }
      continue;
    }

    ++consecutive_failures;
    if (!run.step_iteration(false)) {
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
  return run_trajectory_search(
      problem,
      schedule,
      eval_params,
      budget,
      base_seed,
      callback,
      {.clock_check_mask = CLOCK_CHECK_MASK, .callback_poll_mask = CALLBACK_POLL_MASK},
      [&params](SlotState& state, std::mt19937& random_engine, SearchRun& run) -> void {
        run_local_search_loop(state, params, random_engine, run);
      }
  );
}

}  // namespace cetp::slots::local_search
