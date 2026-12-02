#include "slots/local_search/local_search.hpp"

#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>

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

void run_local_search_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  const std::optional<int> max_improvements = params.max_improvements();
  const std::optional<int> patience = params.patience();
  int64_t improvements = 0;
  int64_t consecutive_failures = 0;

  auto within_limits = [&]() -> bool {
    const bool under_improvements =
        !max_improvements.has_value() || improvements < *max_improvements;
    const bool under_patience = !patience.has_value() || consecutive_failures < *patience;
    return under_improvements && under_patience;
  };

  while (within_limits()) {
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
      if ((!max_improvements.has_value() || improvements < *max_improvements)
          && run.check_budget(true)) {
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
  const bool may_search = !params.max_improvements().has_value() || *params.max_improvements() > 0;
  if (!params.patience().has_value() && may_search && !budget.time_limit().has_value()
      && !callback) {
    throw std::invalid_argument(
        "LS.patience=None requires SearchBudget.time_limit or a cancellation callback"
    );
  }
  return run_trajectory_search(
      problem,
      schedule,
      eval_params,
      budget,
      base_seed,
      callback,
      DEFAULT_TRAJECTORY_POLLING,
      [&params](SlotState& state, std::mt19937& random_engine, SearchRun& run) -> void {
        run_local_search_loop(state, params, random_engine, run);
      }
  );
}

}  // namespace cetp::slots::local_search
