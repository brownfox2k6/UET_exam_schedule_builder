#include "slots/tabu_search/tabu_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/tabu_search/params.hpp"
#include "slots/trajectory_runner.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::tabu_search {
namespace {

constexpr double EPSILON = SearchRun::MIN_IMPROVEMENT;
constexpr int CALLBACK_POLL_MASK = 63;

struct SelectionState {
  // NOLINTBEGIN(*-non-private-*)
  std::optional<NeighborhoodMove> best;
  SlotState::KempeChain best_kempe_chain;
  int tie_count = 0;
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

[[nodiscard]] auto is_move_tabu(const SearchContext& context, const NeighborhoodMove& move)
    -> bool {
  switch (move.kind) {
  case MoveKind::SINGLE_MOVE:
  case MoveKind::KEMPE_CHAIN:
    return context.tabu_until[move.exam_1, move.target_slot] >= context.iteration;
  case MoveKind::SWAP: {
    const int slot_1 = context.state.assigned_slot(move.exam_1);
    const int slot_2 = context.state.assigned_slot(move.exam_2);
    return context.tabu_until[move.exam_1, slot_2] >= context.iteration
           || context.tabu_until[move.exam_2, slot_1] >= context.iteration;
  }
  }
  return false;
}

[[nodiscard]] auto is_admissible(const SearchContext& context, const NeighborhoodMove& move)
    -> bool {
  if (!is_move_tabu(context, move)) {
    return true;
  }
  return (context.state.penalty() + move.delta) < (context.best_penalty - EPSILON);
}

void consider_candidate(
    const SlotState& state,
    SelectionState& selection,
    const NeighborhoodMove& candidate,
    std::mt19937& random_engine
) {
  auto accept_best = [&]() -> void {
    selection.best = candidate;
    if (candidate.kind == MoveKind::KEMPE_CHAIN) {
      state.copy_prepared_kempe_chain(selection.best_kempe_chain);
    }
  };

  if (!selection.best.has_value() || candidate.delta < (selection.best->delta - EPSILON)) {
    accept_best();
    selection.tie_count = 1;
    return;
  }
  if (std::abs(candidate.delta - selection.best->delta) <= EPSILON) {
    ++selection.tie_count;
    if (random_int(random_engine, 0, selection.tie_count) == 0) {
      accept_best();
    }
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
        if (is_admissible(context, candidate)) {
          consider_candidate(state, selection, candidate, context.random_engine);
        }
      }
    }
  }
}

void select_sampled_move(
    const SearchContext& context,
    const Params& params,
    SelectionState& selection
) {
  for (int sample = 0; sample < params.candidate_list_size(); ++sample) {
    const std::optional<NeighborhoodMove> candidate =
        sample_neighborhood_move(context.state, params.move_probabilities(), context.random_engine);
    if (candidate.has_value() && is_admissible(context, *candidate)) {
      consider_candidate(context.state, selection, *candidate, context.random_engine);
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
  if (params.candidate_list_size() == 0) {
    select_exhaustive_1_move(context, selection);
    return;
  }
  select_sampled_move(context, params, selection);
}

void mark_tabu(Matrix<int64_t>& tabu_until, int exam, int slot, int64_t expiry) {
  tabu_until[exam, slot] = std::max(tabu_until[exam, slot], expiry);
}

void apply_selection(
    SlotState& state,
    Matrix<int64_t>& tabu_until,
    const SelectionState& selection,
    int64_t tabu_expiry
) {
  const NeighborhoodMove& move = *selection.best;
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
    const int old_slot = state.assigned_slot(move.exam_1);
    state.apply_kempe_chain(selection.best_kempe_chain, move.delta);
    mark_tabu(tabu_until, move.exam_1, old_slot, tabu_expiry);
    return;
  }
  }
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

    bool improved = false;
    if (selection.best.has_value()) {
      const int tenure = random_int(random_engine, params.min_tenure(), params.max_tenure() + 1);
      apply_selection(state, tabu_until, selection, iteration + int64_t(tenure));
      improved = run.record_candidate(state);
    }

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
  if (!params.num_iters().has_value() && !budget.time_limit().has_value() && !callback) {
    throw std::invalid_argument(
        "Tabu.num_iters=None requires SearchBudget.time_limit or a cancellation callback"
    );
  }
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
