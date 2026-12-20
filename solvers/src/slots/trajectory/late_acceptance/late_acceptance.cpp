#include "slots/trajectory/late_acceptance/late_acceptance.hpp"

#include <algorithm>
#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/trajectory_runner.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::late_acceptance {
namespace {

class LateAcceptancePolicy {
public:
  LateAcceptancePolicy(int history_length, double initial_penalty)
      : fitness_history_(history_length, initial_penalty) {}

  [[nodiscard]] auto accept(const AcceptanceStep& step) noexcept -> bool {
    current_history_index_ = int(valid_steps_ % int64_t(fitness_history_.size()));
    ++valid_steps_;

    const double threshold = fitness_history_[current_history_index_];
    const double tolerance = SearchRun::improvement_tolerance(threshold);
    return step.delta <= 0.0 || (step.current_penalty + step.delta) <= threshold + tolerance;
  }

  void after_sample(double current_penalty) noexcept {
    fitness_history_[current_history_index_] =
        std::min(fitness_history_[current_history_index_], current_penalty);
  }

private:
  Vector<double> fitness_history_;
  int64_t valid_steps_ = 0;
  int current_history_index_ = 0;
};

}  // namespace

auto improve(
    const ProblemData& problem,
    const Schedule& schedule,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  params.validate_stopping(budget, bool(callback));
  const SingleSampleOptions options{
      .move_probabilities = params.move_probabilities(),
      .num_iterations = params.num_iterations(),
  };
  return run_single_sample_trajectory(
      problem,
      schedule,
      evaluation_params,
      budget,
      base_seed,
      callback,
      options,
      [&params](SingleSampleInitialState initial_state) -> LateAcceptancePolicy {
        return {params.history_length(), initial_state.initial_penalty};
      }
  );
}

auto improve_in_place(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    SearchBudget budget,
    uint64_t base_seed
) -> bool {
  params.validate_stopping(budget, false);
  const SingleSampleOptions options{
      .move_probabilities = params.move_probabilities(),
      .num_iterations = params.num_iterations(),
  };
  return run_single_sample_trajectory_in_place(
      state,
      sampler,
      budget,
      base_seed,
      options,
      [&params](SingleSampleInitialState initial_state) -> LateAcceptancePolicy {
        return {params.history_length(), initial_state.initial_penalty};
      }
  );
}

}  // namespace cetp::slots::late_acceptance
