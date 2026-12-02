#include "slots/tabu_search/tabu_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>

#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "problem_data.hpp"
#include "schedule_validation.hpp"
#include "slots/construction.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/tabu_search/params.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::tabu_search {
namespace {

constexpr double EPSILON = SearchRun::MIN_IMPROVEMENT;
constexpr int RECOMPUTE_PENALTY_MASK = 4095;

enum class MoveKind : uint8_t {
  NONE,
  SINGLE_MOVE,
  SWAP,
  KEMPE_CHAIN,
};

struct CandidateMove {
  // NOLINTBEGIN(*-non-private-*)
  MoveKind kind = MoveKind::NONE;
  int exam_1 = -1;
  int exam_2 = -1;
  int target_slot = -1;
  double delta = 0.0;
  // NOLINTEND(*-non-private-*)
};

struct SelectionState {
  // NOLINTBEGIN(*-non-private-*)
  CandidateMove best;
  int tie_count = 0;
  // NOLINTEND(*-non-private-*)
};

struct SearchContext {
  // NOLINTBEGIN(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state;
  const Matrix<int>& tabu_until;
  std::mt19937& random_engine;
  int iteration = 0;
  double best_penalty = 0.0;
  // NOLINTEND(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)
};

[[nodiscard]] auto is_admissible(const SearchContext& context, bool is_tabu, double delta) -> bool {
  if (!is_tabu) {
    return true;
  }
  return (context.state.penalty() + delta) < (context.best_penalty - EPSILON);
}

void consider_candidate(
    SelectionState& selection,
    const CandidateMove& candidate,
    std::mt19937& random_engine
) {
  if (selection.best.kind == MoveKind::NONE || candidate.delta < (selection.best.delta - EPSILON)) {
    selection.best = candidate;
    selection.tie_count = 1;
    return;
  }
  if (std::abs(candidate.delta - selection.best.delta) <= EPSILON) {
    ++selection.tie_count;
    if (random_int(random_engine, 0, selection.tie_count) == 0) {
      selection.best = candidate;
    }
  }
}

void evaluate_single_move(
    const SearchContext& context,
    SelectionState& selection,
    int exam,
    int new_slot
) {
  const double delta = context.state.delta_penalty(exam, new_slot);
  const bool is_tabu = context.tabu_until[exam, new_slot] >= context.iteration;
  if (!is_admissible(context, is_tabu, delta)) {
    return;
  }
  consider_candidate(
      selection,
      {.kind = MoveKind::SINGLE_MOVE, .exam_1 = exam, .target_slot = new_slot, .delta = delta},
      context.random_engine
  );
}

void sample_single_move(const SearchContext& context, SelectionState& selection) {
  const int exam = random_int(context.random_engine, 0, context.state.problem().num_exams);
  if (context.state.conflict_free_count(exam) <= 1) {
    return;
  }
  const int new_slot = context.state.sample_random_conflict_free_slot(exam, context.random_engine);
  if (!context.state.can_move(exam, new_slot)) {
    return;
  }
  evaluate_single_move(context, selection, exam, new_slot);
}

void sample_swap(const SearchContext& context, SelectionState& selection) {
  const int num_exams = context.state.problem().num_exams;
  if (num_exams <= 1) {
    return;
  }
  const int exam_1 = random_int(context.random_engine, 0, num_exams);
  const int exam_2 = random_int(context.random_engine, 0, num_exams);
  if (exam_1 == exam_2 || !context.state.can_swap(exam_1, exam_2)) {
    return;
  }
  const int slot_1 = context.state.assigned_slot(exam_1);
  const int slot_2 = context.state.assigned_slot(exam_2);
  const bool is_tabu = context.tabu_until[exam_1, slot_2] >= context.iteration
                       || context.tabu_until[exam_2, slot_1] >= context.iteration;
  const double delta = context.state.delta_swap(exam_1, exam_2);
  if (!is_admissible(context, is_tabu, delta)) {
    return;
  }
  consider_candidate(
      selection,
      {.kind = MoveKind::SWAP, .exam_1 = exam_1, .exam_2 = exam_2, .delta = delta},
      context.random_engine
  );
}

void sample_kempe_chain(const SearchContext& context, SelectionState& selection) {
  const ProblemData& problem = context.state.problem();
  if (problem.num_slots <= 1) {
    return;
  }
  const int seed_exam = random_int(context.random_engine, 0, problem.num_exams);
  const Span<const int> feasible_slots = problem.feasible_slots_by_exam[seed_exam];
  if (feasible_slots.size() <= 1) {
    return;
  }
  const int slot_offset = random_int(context.random_engine, 0, feasible_slots.size());
  const int target_slot = feasible_slots[slot_offset];
  if (target_slot == context.state.assigned_slot(seed_exam)) {
    return;
  }
  const bool is_tabu = context.tabu_until[seed_exam, target_slot] >= context.iteration;
  const std::optional<double> delta = context.state.delta_kempe_chain(seed_exam, target_slot);
  if (!delta.has_value() || !is_admissible(context, is_tabu, *delta)) {
    return;
  }
  consider_candidate(
      selection,
      {
          .kind = MoveKind::KEMPE_CHAIN,
          .exam_1 = seed_exam,
          .target_slot = target_slot,
          .delta = *delta,
      },
      context.random_engine
  );
}

[[nodiscard]] auto select_exhaustive_1_move(const SearchContext& context) -> CandidateMove {
  SelectionState selection;
  const SlotState& state = context.state;
  for (int exam : state.problem().exams()) {
    const int current_slot = state.assigned_slot(exam);
    for (int new_slot : state.conflict_free_slots(exam)) {
      if (new_slot != current_slot && state.can_fit_capacity(exam, new_slot)) {
        evaluate_single_move(context, selection, exam, new_slot);
      }
    }
  }
  return selection.best;
}

[[nodiscard]] auto select_sampled_move(const SearchContext& context, const Params& params)
    -> CandidateMove {
  SelectionState selection;
  for (int sample = 0; sample < params.candidate_list_size(); ++sample) {
    const double draw = random_double(context.random_engine, 0.0, 1.0);
    if (draw < params.prob_1_move()) {
      sample_single_move(context, selection);
    } else if (draw < params.prob_1_move() + params.prob_kempe()) {
      sample_kempe_chain(context, selection);
    } else {
      sample_swap(context, selection);
    }
  }
  return selection.best;
}

[[nodiscard]] auto select_best_candidate(const SearchContext& context, const Params& params)
    -> CandidateMove {
  if (params.candidate_list_size() == 0) {
    return select_exhaustive_1_move(context);
  }
  return select_sampled_move(context, params);
}

void mark_tabu(Matrix<int>& tabu_until, int exam, int slot, int expiry) {
  tabu_until[exam, slot] = std::max(tabu_until[exam, slot], expiry);
}

void apply_candidate_move(
    SlotState& state,
    Matrix<int>& tabu_until,
    const CandidateMove& move,
    int tabu_expiry
) {
  if (move.kind == MoveKind::SINGLE_MOVE) {
    const int old_slot = state.assigned_slot(move.exam_1);
    state.apply_move(move.exam_1, move.target_slot, move.delta);
    mark_tabu(tabu_until, move.exam_1, old_slot, tabu_expiry);
    return;
  }
  if (move.kind == MoveKind::SWAP) {
    const int slot_1 = state.assigned_slot(move.exam_1);
    const int slot_2 = state.assigned_slot(move.exam_2);
    state.apply_swap(move.exam_1, move.exam_2, move.delta);
    mark_tabu(tabu_until, move.exam_1, slot_1, tabu_expiry);
    mark_tabu(tabu_until, move.exam_2, slot_2, tabu_expiry);
    return;
  }
  if (move.kind == MoveKind::KEMPE_CHAIN) {
    const int old_slot = state.assigned_slot(move.exam_1);
    const bool applied =
        state.try_kempe_chain(move.exam_1, move.target_slot, [](double) -> bool { return true; });
    if (applied) {
      mark_tabu(tabu_until, move.exam_1, old_slot, tabu_expiry);
    }
  }
}

[[nodiscard]] auto run_tabu_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) -> SlotResult {
  run.record_initial(state);

  const ProblemData& problem = state.problem();
  Matrix<int> tabu_until(problem.num_exams, problem.num_slots, 0);
  int moves_applied = 0;

  for (int iteration = 1; iteration <= params.num_iters(); ++iteration) {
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
    const CandidateMove chosen = select_best_candidate(context, params);

    bool improved = false;
    if (chosen.kind != MoveKind::NONE) {
      const int tenure = random_int(random_engine, params.min_tenure(), params.max_tenure() + 1);
      apply_candidate_move(state, tabu_until, chosen, iteration + tenure);
      ++moves_applied;
      if ((moves_applied & RECOMPUTE_PENALTY_MASK) == 0) {
        state.recompute_penalty();
      }
      improved = run.record_candidate(state.assigned_slots(), state.penalty());
    }

    if (!run.step_iteration(improved)) {
      break;
    }
  }

  return run.finalize();
}

}  // namespace

auto solve(
    const ProblemData& problem,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  const evaluation::SlotEvaluator evaluator(problem, eval_params);
  SlotState state(evaluator);
  std::mt19937 random_engine = make_random_engine(base_seed);
  SearchRun run(budget, &callback, &evaluator);

  ConstructionParams construction_params;
  construction_params.set_max_retries(params.max_retries());
  if (!construct_feasible_schedule(state, random_engine, construction_params, &run.clock())) {
    (void)run.check_budget(true);
    return run.finalize();
  }

  return run_tabu_loop(state, params, random_engine, run);
}

auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  validate_schedule(problem, schedule);

  const evaluation::SlotEvaluator evaluator(problem, eval_params);
  SlotState state(evaluator);
  state.load(schedule);
  std::mt19937 random_engine = make_random_engine(base_seed);
  SearchRun run(budget, &callback, &evaluator);

  return run_tabu_loop(state, params, random_engine, run);
}

}  // namespace cetp::slots::tabu_search
