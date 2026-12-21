#include "slots/trajectory/trajectory_improver.hpp"

#include <cstdint>
#include <random>
#include <string_view>
#include <type_traits>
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

template <typename ParamsType, typename OnFinish>
auto run_typed_trajectory(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const ParamsType& params,
    const SearchBudget& budget,
    std::mt19937& random_engine,
    const SlotProgressCallback& callback,
    OnFinish on_finish
) {
  auto execute = [&](auto run_function, PollingOptions polling) {
    SearchRun search_run(budget, callback, polling);
    search_run.record_initial(state);
    run_function(state, sampler, params, random_engine, search_run);
    return on_finish(search_run);
  };
  if constexpr (std::is_same_v<ParamsType, local_search::Params>) {
    return execute(local_search::run, local_search::POLLING_OPTIONS);
  } else if constexpr (std::is_same_v<ParamsType, tabu_search::Params>) {
    return execute(tabu_search::run, tabu_search::POLLING_OPTIONS);
  } else if constexpr (std::is_same_v<ParamsType, simulated_annealing::Params>) {
    return execute(simulated_annealing::run, simulated_annealing::POLLING_OPTIONS);
  } else if constexpr (std::is_same_v<ParamsType, late_acceptance::Params>) {
    return execute(late_acceptance::run, late_acceptance::POLLING_OPTIONS);
  } else if constexpr (std::is_same_v<ParamsType, great_deluge::Params>) {
    return execute(great_deluge::run, great_deluge::POLLING_OPTIONS);
  } else {
    static_assert(false, "Unhandled TrajectoryParams alternative");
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
        return run_typed_trajectory(
            state, sampler, typed_params, budget, random_engine, callback, on_finish
        );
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
  (void)validate_schedule(problem, schedule);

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
  const SlotProgressCallback no_callback;
  return run_trajectory(
      state,
      sampler,
      params,
      budget,
      base_seed,
      no_callback,
      [&state](SearchRun& search_run) -> bool {
        search_run.restore_incumbent(state);
        return search_run.stopped_early();
      }
  );
}

}  // namespace cetp::slots
