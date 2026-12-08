#include "slots/tabu_search/tabu_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/move_probabilities.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/tabu_search/params.hpp"
#include "slots/trajectory_runner.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::tabu_search {
namespace {

constexpr int CALLBACK_POLL_MASK = 63;
constexpr int MAX_SAMPLE_ATTEMPT_MULTIPLIER = 4;
constexpr int DIVERSIFICATION_PERTURB_MOVES = 3;
constexpr int DIVERSIFICATION_MAX_ATTEMPTS = 24;

struct SelectionState {
  // NOLINTBEGIN(*-non-private-*)
  std::optional<NeighborhoodMove> best;
  SlotState::KempeChain best_kempe_chain;
  int tie_count = 0;

  std::optional<NeighborhoodMove> fallback;
  SlotState::KempeChain fallback_kempe_chain;
  int64_t fallback_expiry = INT64_MAX;
  int fallback_tie_count = 0;
  // NOLINTEND(*-non-private-*)
};

struct SearchContext {
  // NOLINTBEGIN(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state;
  const Matrix<int64_t>& tabu_until;
  std::mt19937& random_engine;
  int64_t iteration = 0;
  double best_penalty = 0.0;
  // NOLINTEND(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)
};

[[nodiscard]] auto move_tabu_expiry(const SearchContext& context, const NeighborhoodMove& move)
    -> int64_t {
  switch (move.kind) {
  case MoveKind::SINGLE_MOVE:
    return context.tabu_until[move.exam_1, move.target_slot];
  case MoveKind::KEMPE_CHAIN: {
    const Span<const int> exams = context.state.prepared_kempe_exams();
    const Span<const int> destination_slots = context.state.prepared_kempe_destination_slots();
    int64_t max_expiry = 0;
    for (int index = 0; index < exams.size(); ++index) {
      max_expiry = std::max(max_expiry, context.tabu_until[exams[index], destination_slots[index]]);
    }
    return max_expiry;
  }
  case MoveKind::SWAP: {
    const int slot_1 = context.state.assigned_slot(move.exam_1);
    const int slot_2 = context.state.assigned_slot(move.exam_2);
    return std::max(
        context.tabu_until[move.exam_1, slot_2],
        context.tabu_until[move.exam_2, slot_1]
    );
  }
  }
  return 0;
}

[[nodiscard]] auto meets_aspiration(const SearchContext& context, const NeighborhoodMove& move)
    -> bool {
  return (context.state.penalty() + move.delta)
         < (context.best_penalty - SearchRun::improvement_tolerance(context.best_penalty));
}

void consider_admissible(
    const SlotState& state,
    SelectionState& selection,
    const NeighborhoodMove& candidate,
    std::mt19937& random_engine
) {
  const double tolerance = SearchRun::improvement_tolerance(state.penalty());
  auto accept_best = [&]() -> void {
    selection.best = candidate;
    if (candidate.kind == MoveKind::KEMPE_CHAIN) {
      state.copy_prepared_kempe_chain(selection.best_kempe_chain);
    }
  };

  if (!selection.best.has_value() || candidate.delta < (selection.best->delta - tolerance)) {
    accept_best();
    selection.tie_count = 1;
    return;
  }
  if (std::abs(candidate.delta - selection.best->delta) <= tolerance) {
    ++selection.tie_count;
    if (random_int(random_engine, 0, selection.tie_count) == 0) {
      accept_best();
    }
  }
}

void consider_fallback(
    const SlotState& state,
    SelectionState& selection,
    const NeighborhoodMove& candidate,
    int64_t expiry,
    std::mt19937& random_engine
) {
  const double tolerance = SearchRun::improvement_tolerance(state.penalty());
  auto accept_fallback = [&]() -> void {
    selection.fallback = candidate;
    selection.fallback_expiry = expiry;
    if (candidate.kind == MoveKind::KEMPE_CHAIN) {
      state.copy_prepared_kempe_chain(selection.fallback_kempe_chain);
    }
  };

  const bool strictly_better = !selection.fallback.has_value() || expiry < selection.fallback_expiry
                               || (expiry == selection.fallback_expiry
                                   && candidate.delta < (selection.fallback->delta - tolerance));
  if (strictly_better) {
    accept_fallback();
    selection.fallback_tie_count = 1;
    return;
  }
  if (expiry == selection.fallback_expiry
      && std::abs(candidate.delta - selection.fallback->delta) <= tolerance) {
    ++selection.fallback_tie_count;
    if (random_int(random_engine, 0, selection.fallback_tie_count) == 0) {
      accept_fallback();
    }
  }
}

void evaluate_candidate(
    const SearchContext& context,
    SelectionState& selection,
    const NeighborhoodMove& candidate
) {
  const int64_t expiry = move_tabu_expiry(context, candidate);
  if (expiry < context.iteration || meets_aspiration(context, candidate)) {
    consider_admissible(context.state, selection, candidate, context.random_engine);
    return;
  }
  if (!selection.best.has_value()) {
    consider_fallback(context.state, selection, candidate, expiry, context.random_engine);
  }
}

void select_exhaustive_1_move(const SearchContext& context, SelectionState& selection) {
  const SlotState& state = context.state;
  for (int exam : state.problem().exams()) {
    const int current_slot = state.assigned_slot(exam);
    for (int new_slot : state.conflict_free_slots(exam)) {
      if (new_slot != current_slot && state.can_fit_capacity(exam, new_slot)) {
        const NeighborhoodMove candidate{
            .kind = MoveKind::SINGLE_MOVE,
            .exam_1 = exam,
            .target_slot = new_slot,
            .delta = state.delta_penalty(exam, new_slot),
        };
        evaluate_candidate(context, selection, candidate);
      }
    }
  }
}

void select_sampled_move(
    const SearchContext& context,
    const Params& params,
    SelectionState& selection
) {
  const int target_candidates = params.candidate_list_size();
  const int max_attempts = target_candidates * MAX_SAMPLE_ATTEMPT_MULTIPLIER;
  int feasible_found = 0;
  for (int attempt = 0; attempt < max_attempts && feasible_found < target_candidates; ++attempt) {
    const std::optional<NeighborhoodMove> candidate =
        sample_neighborhood_move(context.state, params.move_probabilities(), context.random_engine);
    if (candidate.has_value()) {
      ++feasible_found;
      evaluate_candidate(context, selection, *candidate);
    }
  }
}

void select_best_candidate(
    const SearchContext& context,
    const Params& params,
    SelectionState& selection
) {
  selection.best.reset();
  selection.tie_count = 0;
  selection.fallback.reset();
  selection.fallback_expiry = INT64_MAX;
  selection.fallback_tie_count = 0;
  if (params.candidate_list_size() == 0) {
    select_exhaustive_1_move(context, selection);
    return;
  }
  select_sampled_move(context, params, selection);
}

void mark_tabu(Matrix<int64_t>& tabu_until, int exam, int slot, int64_t expiry) {
  tabu_until[exam, slot] = std::max(tabu_until[exam, slot], expiry);
}

void apply_chosen_move(
    SlotState& state,
    Matrix<int64_t>& tabu_until,
    const NeighborhoodMove& move,
    const SlotState::KempeChain& kempe_chain,
    int64_t tabu_expiry
) {
  switch (move.kind) {
  case MoveKind::SINGLE_MOVE: {
    const int old_slot = state.assigned_slot(move.exam_1);
    state.apply_move(move.exam_1, move.target_slot, move.delta);
    mark_tabu(tabu_until, move.exam_1, old_slot, tabu_expiry);
    return;
  }
  case MoveKind::SWAP: {
    const int slot_1 = state.assigned_slot(move.exam_1);
    const int slot_2 = state.assigned_slot(move.exam_2);
    state.apply_swap(move.exam_1, move.exam_2, move.delta);
    mark_tabu(tabu_until, move.exam_1, slot_1, tabu_expiry);
    mark_tabu(tabu_until, move.exam_2, slot_2, tabu_expiry);
    return;
  }
  case MoveKind::KEMPE_CHAIN: {
    for (int exam : kempe_chain.exams) {
      mark_tabu(tabu_until, exam, state.assigned_slot(exam), tabu_expiry);
    }
    state.apply_kempe_chain(kempe_chain, move.delta);
    return;
  }
  }
}

[[nodiscard]] auto commit_selection(
    SlotState& state,
    Matrix<int64_t>& tabu_until,
    const SelectionState& selection,
    const Params& params,
    int64_t iteration,
    std::mt19937& random_engine,
    SearchRun& run
) -> bool {
  const NeighborhoodMove* chosen = nullptr;
  const SlotState::KempeChain* chosen_chain = nullptr;
  if (selection.best.has_value()) {
    chosen = &*selection.best;
    chosen_chain = &selection.best_kempe_chain;
  } else if (selection.fallback.has_value()) {
    chosen = &*selection.fallback;
    chosen_chain = &selection.fallback_kempe_chain;
  }
  if (chosen == nullptr) {
    return false;
  }
  const int tenure = random_int_inclusive(random_engine, params.min_tenure(), params.max_tenure());
  apply_chosen_move(state, tabu_until, *chosen, *chosen_chain, iteration + int64_t(tenure));
  return run.record_candidate(state);
}

void diversify_from_incumbent(
    SlotState& state,
    Matrix<int64_t>& tabu_until,
    const SearchRun& run,
    const Params& params,
    std::mt19937& random_engine
) {
  if (run.has_incumbent()) {
    state.load(run.best_schedule());
  }
  tabu_until.fill(0);
  const MoveProbabilities kempe_first{.prob_1_move = 0.0, .prob_kempe = 1.0};
  int applied = 0;
  for (int attempt = 0;
       attempt < DIVERSIFICATION_MAX_ATTEMPTS && applied < DIVERSIFICATION_PERTURB_MOVES;
       ++attempt) {
    const MoveProbabilities& probs =
        attempt < (DIVERSIFICATION_MAX_ATTEMPTS / 2) ? kempe_first : params.move_probabilities();
    const std::optional<NeighborhoodMove> move =
        sample_neighborhood_move(state, probs, random_engine);
    if (move.has_value()) {
      apply_neighborhood_move(state, *move);
      ++applied;
    }
  }
}

[[nodiscard]] auto maybe_diversify(
    SlotState& state,
    Matrix<int64_t>& tabu_until,
    SearchRun& run,
    const Params& params,
    std::mt19937& random_engine,
    int64_t& stagnation_iters,
    bool improved
) -> bool {
  const std::optional<int> patience = params.diversification_patience();
  if (!patience.has_value()) {
    return improved;
  }
  if (improved) {
    stagnation_iters = 0;
    return true;
  }
  ++stagnation_iters;
  if (stagnation_iters < *patience) {
    return false;
  }
  diversify_from_incumbent(state, tabu_until, run, params, random_engine);
  stagnation_iters = 0;
  return run.record_candidate(state);
}

void run_tabu_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  const ProblemData& problem = state.problem();
  Matrix<int64_t> tabu_until(problem.num_exams, problem.num_slots, 0);
  SelectionState selection;
  int64_t stagnation_iters = 0;

  const std::optional<int> num_iters = params.num_iters();
  for (int64_t iteration = 1; !num_iters.has_value() || iteration <= *num_iters; ++iteration) {
    if (run.check_budget()) {
      break;
    }

    const SearchContext context{
        .state = state,
        .tabu_until = tabu_until,
        .random_engine = random_engine,
        .iteration = iteration,
        .best_penalty = run.best_penalty(),
    };
    select_best_candidate(context, params, selection);

    bool improved =
        commit_selection(state, tabu_until, selection, params, iteration, random_engine, run);
    improved =
        maybe_diversify(state, tabu_until, run, params, random_engine, stagnation_iters, improved);
    if (!run.step_iteration(improved)) {
      break;
    }
  }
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
  validate_stopping_condition(
      params.num_iters().has_value(),
      budget,
      bool(callback),
      "Tabu.num_iters"
  );
  return run_trajectory_search(
      problem,
      schedule,
      eval_params,
      budget,
      base_seed,
      callback,
      {.clock_check_mask = 0, .callback_poll_mask = CALLBACK_POLL_MASK},
      [&params](SlotState& state, std::mt19937& random_engine, SearchRun& run) -> void {
        run_tabu_loop(state, params, random_engine, run);
      }
  );
}

}  // namespace cetp::slots::tabu_search
