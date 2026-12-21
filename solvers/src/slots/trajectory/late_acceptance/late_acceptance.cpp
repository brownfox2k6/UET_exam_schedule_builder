#include "slots/trajectory/late_acceptance/late_acceptance.hpp"

#include <algorithm>
#include <cstdint>
#include <random>

#include "slots/core/neighborhood.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/tolerance.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "slots/trajectory/single_sample_loop.hpp"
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
    const double tolerance = improvement_tolerance(threshold);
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

void run(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& search_run
) {
  const SingleSampleOptions options{
      .move_probabilities = params.move_probabilities(),
      .num_iterations = params.num_iterations(),
  };
  run_single_sample_loop(
      state,
      sampler,
      random_engine,
      search_run,
      options,
      [&params](SingleSampleInitialState initial_state) -> LateAcceptancePolicy {
        return {params.history_length(), initial_state.initial_penalty};
      }
  );
}

}  // namespace cetp::slots::late_acceptance
