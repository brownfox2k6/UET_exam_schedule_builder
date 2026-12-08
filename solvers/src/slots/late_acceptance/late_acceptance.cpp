#include "slots/late_acceptance/late_acceptance.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <random>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/late_acceptance/params.hpp"
#include "slots/move_probabilities.hpp"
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

struct LahcState {
  // NOLINTBEGIN(*-non-private-*)
  Vector<double> fitness_history;
  int64_t valid_steps = 0;
  double best_seen_penalty = 0.0;
  int64_t stagnation_steps = 0;
  // NOLINTEND(*-non-private-*)
};

[[nodiscard]] auto apply_lahc_move(
    SlotState& state,
    LahcState& lahc,
    int history_length,
    const std::optional<NeighborhoodMove>& move
) -> bool {
  if (!move.has_value()) {
    return false;
  }
  const int history_index = int(lahc.valid_steps % int64_t(history_length));
  ++lahc.valid_steps;

  bool accepted = false;
  const double current_penalty = state.penalty();
  const double candidate_penalty = current_penalty + move->delta;
  const double threshold = lahc.fitness_history[history_index];
  const double tolerance = SearchRun::improvement_tolerance(threshold);
  if (move->delta <= 0.0 || candidate_penalty <= threshold + tolerance) {
    apply_neighborhood_move(state, *move);
    accepted = true;
  }
  lahc.fitness_history[history_index] =
      std::min(lahc.fitness_history[history_index], state.penalty());
  return accepted;
}

void restart_from_incumbent(
    SlotState& state,
    LahcState& lahc,
    const Params& params,
    const SearchRun& run,
    std::mt19937& random_engine
) {
  if (run.has_incumbent()) {
    state.load(run.best_schedule());
  }
  const bool allow_kempe = params.prob_kempe() > 0.0;
  const MoveProbabilities kempe_first{
      .prob_1_move = 0.0,
      .prob_kempe = 1.0,
      .guided_prob = params.guided_prob(),
  };
  int applied = 0;
  for (int attempt = 0; attempt < RESTART_MAX_ATTEMPTS && applied < RESTART_PERTURB_MOVES;
       ++attempt) {
    const bool try_kempe = allow_kempe && attempt < (RESTART_MAX_ATTEMPTS / 2);
    const MoveProbabilities& probs = try_kempe ? kempe_first : params.move_probabilities();
    const std::optional<NeighborhoodMove> move =
        sample_neighborhood_move(state, probs, random_engine);
    if (move.has_value()) {
      apply_neighborhood_move(state, *move);
      ++applied;
    }
  }
  lahc.fitness_history.assign(params.history_length(), state.penalty());
  lahc.best_seen_penalty = std::min(lahc.best_seen_penalty, state.penalty());
  lahc.stagnation_steps = 0;
}

[[nodiscard]] auto maybe_restart(
    SlotState& state,
    LahcState& lahc,
    const Params& params,
    bool accepted,
    const SearchRun& run,
    std::mt19937& random_engine
) -> bool {
  const std::optional<int> restart_patience = params.restart_patience();
  if (!restart_patience.has_value()) {
    return false;
  }
  const double tolerance = SearchRun::improvement_tolerance(lahc.best_seen_penalty);
  if (accepted && state.penalty() < (lahc.best_seen_penalty - tolerance)) {
    lahc.best_seen_penalty = state.penalty();
    lahc.stagnation_steps = 0;
    return false;
  }
  ++lahc.stagnation_steps;
  if (lahc.stagnation_steps < *restart_patience) {
    return false;
  }
  restart_from_incumbent(state, lahc, params, run, random_engine);
  return true;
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
  LahcState lahc;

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
      [&lahc, &params](
          SlotState& state,
          const std::optional<NeighborhoodMove>& move,
          int64_t,
          std::mt19937& random_engine,
          const SearchRun& run
      ) -> bool {
        if (lahc.fitness_history.empty()) {
          lahc.best_seen_penalty = state.penalty();
          lahc.fitness_history.assign(params.history_length(), lahc.best_seen_penalty);
        }
        const bool accepted = apply_lahc_move(state, lahc, params.history_length(), move);
        const bool restarted = maybe_restart(state, lahc, params, accepted, run, random_engine);
        return accepted || restarted;
      }
  );
}

}  // namespace cetp::slots::late_acceptance
