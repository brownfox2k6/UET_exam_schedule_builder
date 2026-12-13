#include "slots/trajectory/local_search/local_search.hpp"

#include <cstdint>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "evaluation/params.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/trajectory_runner.hpp"
#include "slots/trajectory/local_search/params.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::local_search {
namespace {

struct LoopProgress {
  int64_t max_improvements = INT64_MAX;
  int64_t patience = INT64_MAX;
  int64_t improvements = 0;
  int64_t consecutive_failures = 0;
  bool stopped = false;
};

[[nodiscard]] auto has_more_improvements(const LoopProgress& progress) noexcept -> bool {
  return progress.improvements < progress.max_improvements;
}

[[nodiscard]] auto within_limits(const LoopProgress& progress) noexcept -> bool {
  return has_more_improvements(progress) && progress.consecutive_failures < progress.patience;
}

void record_improvement(SlotState& state, SearchRun& run, LoopProgress& progress) {
  const bool improved = run.record_candidate(state);
  if (improved) {
    progress.consecutive_failures = 0;
    ++progress.improvements;
  } else {
    if (run.has_incumbent()) {
      state.load(run.best_schedule());
    }
    ++progress.consecutive_failures;
  }
  if (!run.step_iteration(improved)) {
    progress.stopped = true;
    return;
  }
  if (has_more_improvements(progress) && run.check_budget(true)) {
    progress.stopped = true;
  }
}

void record_failure(SearchRun& run, LoopProgress& progress) {
  ++progress.consecutive_failures;
  if (!run.step_iteration(false)) {
    progress.stopped = true;
  }
}

void run_local_search_loop(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  LoopProgress progress{
      .max_improvements = resolve_optional_limit(params.max_improvements()),
      .patience = resolve_optional_limit(params.patience()),
  };

  while (within_limits(progress)) {
    if (run.check_budget()) {
      break;
    }
    const std::optional<NeighborhoodMove> move =
        sampler.sample(state, params.move_probabilities(), random_engine);
    const double tolerance = SearchRun::improvement_tolerance(state.penalty());
    if (move.has_value() && move->delta < -tolerance) {
      state.apply_reassignments(move->transitions, move->delta);
      record_improvement(state, run, progress);
    } else {
      record_failure(run, progress);
    }
    if (progress.stopped) {
      break;
    }
  }
}

}  // namespace

auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  const bool may_search = !params.max_improvements().has_value() || *params.max_improvements() > 0;
  validate_stopping_condition(
      params.patience().has_value() || !may_search, budget, bool(callback), "LS.patience"
  );
  return run_trajectory_search(
      problem,
      schedule,
      evaluation_params,
      budget,
      base_seed,
      callback,
      DEFAULT_TRAJECTORY_POLLING,
      [&params](
          SlotState& state,
          NeighborhoodSampler& sampler,
          std::mt19937& random_engine,
          SearchRun& run
      ) -> void { run_local_search_loop(state, sampler, params, random_engine, run); }
  );
}

}  // namespace cetp::slots::local_search
