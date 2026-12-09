#include "slots/late_acceptance/late_acceptance.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/late_acceptance/params.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/trajectory_runner.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::late_acceptance {
namespace {

constexpr int RESTART_PERTURB_MOVES = 2;
constexpr int RESTART_MAX_ATTEMPTS = 16;

class LateAcceptancePolicy {
public:
  explicit LateAcceptancePolicy(const Params& params)
      : params_(params),
        stagnation_(params.restart_patience()) {}

  void init(const TrajectoryContext& context) {
    fitness_history_.assign(params_.history_length(), context.state.penalty());
  }

  [[nodiscard]] auto step(
      const TrajectoryContext& context,
      const std::optional<NeighborhoodMove>& move
  ) -> bool {
    if (!move.has_value()) {
      return false;
    }
    const int history_index = int(valid_steps_ % int64_t(params_.history_length()));
    ++valid_steps_;

    bool accepted = false;
    const double candidate_penalty = context.state.penalty() + move->delta;
    const double threshold = fitness_history_[history_index];
    const double tolerance = SearchRun::improvement_tolerance(threshold);
    if (move->delta <= 0.0 || candidate_penalty <= threshold + tolerance) {
      apply_neighborhood_move(context.state, *move);
      accepted = true;
    }
    fitness_history_[history_index] =
        std::min(fitness_history_[history_index], context.state.penalty());
    return accepted;
  }

  [[nodiscard]] auto post_step(const TrajectoryContext& context, bool improved) -> bool {
    if (!stagnation_.record(improved)) {
      return false;
    }
    if (context.run.has_incumbent()) {
      context.state.load(context.run.best_schedule());
    }
    perturb_state(
        context.state,
        params_.move_probabilities(),
        {.target_moves = RESTART_PERTURB_MOVES, .max_attempts = RESTART_MAX_ATTEMPTS},
        context.random_engine
    );
    fitness_history_.assign(params_.history_length(), context.state.penalty());
    return true;
  }

private:
  const Params& params_;  // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
  Vector<double> fitness_history_;
  int64_t valid_steps_ = 0;
  StagnationCounter stagnation_;
};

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
  return run_single_move_trajectory(
      problem,
      schedule,
      params.num_iters(),
      params.move_probabilities(),
      eval_params,
      budget,
      base_seed,
      callback,
      "LAHC.num_iters",
      LateAcceptancePolicy(params)
  );
}

}  // namespace cetp::slots::late_acceptance
