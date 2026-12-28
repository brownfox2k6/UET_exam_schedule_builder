#include "slots/trajectory/trajectory_improver.hpp"

#include <cstdint>
#include <random>
#include <variant>

#include "domain/problem_data.hpp"
#include "domain/schedule_validation.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/common/neighborhood.hpp"
#include "slots/trajectory/great_deluge/great_deluge.hpp"
#include "slots/trajectory/great_deluge/params.hpp"
#include "slots/trajectory/late_acceptance/late_acceptance.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "slots/trajectory/local_search/local_search.hpp"
#include "slots/trajectory/local_search/params.hpp"
#include "slots/trajectory/params.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "slots/trajectory/simulated_annealing/simulated_annealing.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "slots/trajectory/tabu_search/tabu_search.hpp"
#include "slots/trajectory/trajectory_intensifier.hpp"
#include "utils/random.hpp"

namespace cetp::slots {
namespace {

template <typename... Ts>
struct Overloaded : Ts... {
  using Ts::operator()...;
};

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
  auto execute = [&](auto run_function, PollingOptions polling, const auto& typed_params) -> auto {
    SearchRun search_run(budget, callback, polling);
    search_run.record_initial(state);
    run_function(state, sampler, typed_params, random_engine, search_run);
    return on_finish(search_run);
  };
  return std::visit(
      Overloaded{
          [&](const local_search::Params& typed_params) -> auto {
            return execute(local_search::run, local_search::POLLING_OPTIONS, typed_params);
          },
          [&](const tabu_search::Params& typed_params) -> auto {
            return execute(tabu_search::run, tabu_search::POLLING_OPTIONS, typed_params);
          },
          [&](const simulated_annealing::Params& typed_params) -> auto {
            return execute(
                simulated_annealing::run, simulated_annealing::POLLING_OPTIONS, typed_params
            );
          },
          [&](const late_acceptance::Params& typed_params) -> auto {
            return execute(late_acceptance::run, late_acceptance::POLLING_OPTIONS, typed_params);
          },
          [&](const great_deluge::Params& typed_params) -> auto {
            return execute(great_deluge::run, great_deluge::POLLING_OPTIONS, typed_params);
          },
      },
      params
  );
}

}  // namespace

auto improve_slots(
    const ProblemData& problem,
    ScheduleView schedule,
    const TrajectoryParams& params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  validate_stopping(params, budget, bool(callback));
  validate_and_build_slot_loads(problem, schedule);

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

auto TrajectoryIntensifier::intensify(
    SlotState& state,
    const TrajectoryParams& params,
    SearchBudget budget,
    uint64_t base_seed
) -> bool {
  validate_stopping(params, budget, false);
  const SlotProgressCallback no_callback;
  return run_trajectory(
      state,
      sampler_,
      params,
      budget,
      base_seed,
      no_callback,
      [&state](SearchRun& search_run) -> bool {
        search_run.restore_incumbent(state);
        return search_run.is_stopped_early();
      }
  );
}

}  // namespace cetp::slots
