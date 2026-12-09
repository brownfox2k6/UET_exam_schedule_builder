#include "slots/late_acceptance/late_acceptance.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <random>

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

struct LateAcceptanceState {
  // NOLINTBEGIN(*-non-private-*)
  Vector<double> fitness_history;
  int64_t valid_steps = 0;
  double best_seen_penalty = 0.0;
  int64_t stagnation_steps = 0;
  // NOLINTEND(*-non-private-*)
};

[[nodiscard]] auto apply_late_acceptance_move(
    SlotState& state,
    LateAcceptanceState& acceptance_state,
    int history_length,
    const std::optional<NeighborhoodMove>& move
) -> bool {
  if (!move.has_value()) {
    return false;
  }
  const int history_index = int(acceptance_state.valid_steps % int64_t(history_length));
  ++acceptance_state.valid_steps;

  bool accepted = false;
  const double current_penalty = state.penalty();
  const double candidate_penalty = current_penalty + move->delta;
  const double threshold = acceptance_state.fitness_history[history_index];
  const double tolerance = SearchRun::improvement_tolerance(threshold);
  if (move->delta <= 0.0 || candidate_penalty <= threshold + tolerance) {
    apply_neighborhood_move(state, *move);
    accepted = true;
  }
  acceptance_state.fitness_history[history_index] =
      std::min(acceptance_state.fitness_history[history_index], state.penalty());
  return accepted;
}

void restart_from_incumbent(
    SlotState& state,
    LateAcceptanceState& acceptance_state,
    const Params& params,
    const SearchRun& run,
    std::mt19937& random_engine
) {
  if (run.has_incumbent()) {
    state.load(run.best_schedule());
  }
  perturb_state(
      state,
      params.move_probabilities(),
      {.target_moves = RESTART_PERTURB_MOVES, .max_attempts = RESTART_MAX_ATTEMPTS},
      random_engine
  );
  acceptance_state.fitness_history.assign(params.history_length(), state.penalty());
  acceptance_state.best_seen_penalty =
      std::min(acceptance_state.best_seen_penalty, state.penalty());
  acceptance_state.stagnation_steps = 0;
}

[[nodiscard]] auto restart_if_stagnated(
    SlotState& state,
    LateAcceptanceState& acceptance_state,
    const Params& params,
    bool accepted,
    const SearchRun& run,
    std::mt19937& random_engine
) -> bool {
  const std::optional<int> restart_patience = params.restart_patience();
  if (!restart_patience.has_value()) {
    return false;
  }
  const double tolerance = SearchRun::improvement_tolerance(acceptance_state.best_seen_penalty);
  if (accepted && state.penalty() < (acceptance_state.best_seen_penalty - tolerance)) {
    acceptance_state.best_seen_penalty = state.penalty();
    acceptance_state.stagnation_steps = 0;
    return false;
  }
  ++acceptance_state.stagnation_steps;
  if (acceptance_state.stagnation_steps < *restart_patience) {
    return false;
  }
  restart_from_incumbent(state, acceptance_state, params, run, random_engine);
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
  LateAcceptanceState acceptance_state;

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
      [&acceptance_state, &params](
          SlotState& state,
          const std::optional<NeighborhoodMove>& move,
          int64_t,
          std::mt19937& random_engine,
          const SearchRun& run
      ) -> bool {
        if (acceptance_state.fitness_history.empty()) {
          acceptance_state.best_seen_penalty = state.penalty();
          acceptance_state.fitness_history.assign(
              params.history_length(),
              acceptance_state.best_seen_penalty
          );
        }
        const bool accepted =
            apply_late_acceptance_move(state, acceptance_state, params.history_length(), move);
        const bool restarted =
            restart_if_stagnated(state, acceptance_state, params, accepted, run, random_engine);
        return accepted || restarted;
      }
  );
}

}  // namespace cetp::slots::late_acceptance
