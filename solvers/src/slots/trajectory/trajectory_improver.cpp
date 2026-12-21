#include "slots/trajectory/trajectory_improver.hpp"

#include <cstdint>
#include <random>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "domain/problem_data.hpp"
#include "domain/schedule_validation.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/great_deluge/great_deluge.hpp"
#include "slots/trajectory/great_deluge/params.hpp"
#include "slots/trajectory/late_acceptance/late_acceptance.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "slots/trajectory/local_search/local_search.hpp"
#include "slots/trajectory/local_search/params.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "slots/trajectory/simulated_annealing/simulated_annealing.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "slots/trajectory/tabu_search/tabu_search.hpp"
#include "utils/exception.hpp"
#include "utils/random.hpp"

namespace cetp::slots {
namespace {

constexpr PollingOptions DEFAULT_TRAJECTORY_POLLING{
    .clock_check_mask = 255,
    .callback_poll_mask = 1023,
};

template <typename ParamsType>
[[nodiscard]] auto polling_options_for_type() noexcept -> PollingOptions {
  if constexpr (std::is_same_v<ParamsType, tabu_search::Params>) {
    return tabu_search::POLLING_OPTIONS;
  } else {
    return DEFAULT_TRAJECTORY_POLLING;
  }
}

template <typename ParamsType>
void execute_typed_trajectory(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const ParamsType& params,
    std::mt19937& random_engine,
    SearchRun& search_run
) {
  if constexpr (std::is_same_v<ParamsType, local_search::Params>) {
    local_search::run(state, sampler, params, random_engine, search_run);
  } else if constexpr (std::is_same_v<ParamsType, tabu_search::Params>) {
    tabu_search::run(state, sampler, params, random_engine, search_run);
  } else if constexpr (std::is_same_v<ParamsType, simulated_annealing::Params>) {
    simulated_annealing::run(state, sampler, params, random_engine, search_run);
  } else if constexpr (std::is_same_v<ParamsType, late_acceptance::Params>) {
    late_acceptance::run(state, sampler, params, random_engine, search_run);
  } else if constexpr (std::is_same_v<ParamsType, great_deluge::Params>) {
    great_deluge::run(state, sampler, params, random_engine, search_run);
  } else {
    std::unreachable();
  }
}

template <typename OnFinish>
auto run_trajectory(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const TrajectoryParams& params,
    const SearchBudget& budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback,
    OnFinish on_finish
) {
  std::mt19937 random_engine = make_random_engine(base_seed);
  return std::visit(
      [&](const auto& typed_params) {
        using ParamsType = std::decay_t<decltype(typed_params)>;
        SearchRun search_run(budget, callback, polling_options_for_type<ParamsType>());
        search_run.record_initial(state);
        execute_typed_trajectory(state, sampler, typed_params, random_engine, search_run);
        return on_finish(search_run);
      },
      params
  );
}

}  // namespace

void validate_stopping(
    const TrajectoryParams& params,
    const SearchBudget& budget,
    bool has_callback
) {
  std::visit(
      [&budget, has_callback](const auto& typed_params) -> void {
        typed_params.validate_stopping(budget, has_callback);
      },
      params
  );
}

void validate_self_stopping(const TrajectoryParams& params, std::string_view context_label) {
  std::visit(
      [context_label](const auto& typed_params) -> void {
        if (!typed_params.has_finite_stopping_limit()) {
          throw invalid_argument(
              "{} must define a finite self-stopping limit ({}=None)",
              context_label,
              typed_params.stopping_parameter_label()
          );
        }
      },
      params
  );
}

auto improve_slots(
    const ProblemData& problem,
    const Schedule& schedule,
    const TrajectoryParams& params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  validate_stopping(params, budget, bool(callback));
  validate_schedule(problem, schedule);

  const evaluation::SlotEvaluator evaluator(problem, evaluation_params);
  SlotState state(evaluator);
  state.load(schedule);
  NeighborhoodSampler sampler(problem);
  return run_trajectory(
      state, sampler, params, budget, base_seed, callback, [](SearchRun& search_run) -> SlotResult {
        return search_run.finalize();
      }
  );
}

auto improve_slots_in_place(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const TrajectoryParams& params,
    SearchBudget budget,
    uint64_t base_seed
) -> bool {
  validate_stopping(params, budget, false);
  (void)state.recompute_exact_penalty_breakdown();
  const SlotProgressCallback no_callback;
  return run_trajectory(
      state,
      sampler,
      params,
      budget,
      base_seed,
      no_callback,
      [&state](SearchRun& search_run) -> bool {
        if (search_run.has_incumbent() && state.assigned_slots() != search_run.best_schedule()) {
          state.load(search_run.best_schedule());
        }
        return search_run.stopped_early();
      }
  );
}

}  // namespace cetp::slots
