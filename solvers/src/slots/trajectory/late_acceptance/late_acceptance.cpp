#include "slots/trajectory/late_acceptance/late_acceptance.hpp"

#include <algorithm>
#include <random>

#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/tolerance.hpp"
#include "slots/trajectory/common/neighborhood.hpp"
#include "slots/trajectory/common/single_sample_loop.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::late_acceptance {
namespace {

class LateAcceptancePolicy {
public:
  LateAcceptancePolicy(int history_length, double initial_penalty)
      : fitness_history_(history_length, initial_penalty) {}

  [[nodiscard]] auto accept(const AcceptanceStep& step) noexcept -> bool {
    current_history_index_ = next_history_index_;
    if (++next_history_index_ == fitness_history_.size()) {
      next_history_index_ = 0;
    }

    const double threshold = fitness_history_[current_history_index_];
    const double tolerance = improvement_tolerance(threshold);
    return step.delta <= 0.0 || (step.current_penalty + step.delta) <= threshold + tolerance;
  }

  // Updates the history slot selected by the immediately preceding `accept()` call.
  void after_sample(double current_penalty) noexcept {
    fitness_history_[current_history_index_] =
        std::min(fitness_history_[current_history_index_], current_penalty);
  }

private:
  Vector<double> fitness_history_;
  int next_history_index_ = 0;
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
