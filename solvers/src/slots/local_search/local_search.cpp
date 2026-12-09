#include "slots/local_search/local_search.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/local_search/params.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/trajectory_runner.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::local_search {
namespace {

constexpr double SWAP_PROBABILITY_EPSILON = 1e-12;
constexpr int64_t SYSTEMATIC_BUDGET_POLL_MASK = 255;

struct LoopProgress {
  // NOLINTBEGIN(*-non-private-*)
  std::optional<int> max_improvements;
  std::optional<int> patience;
  int64_t improvements = 0;
  int64_t consecutive_failures = 0;
  bool stopped = false;
  // NOLINTEND(*-non-private-*)

  [[nodiscard]] auto within_limits() const noexcept -> bool {
    const bool under_improvements =
        !max_improvements.has_value() || improvements < *max_improvements;
    const bool under_patience = !patience.has_value() || consecutive_failures < *patience;
    return under_improvements && under_patience;
  }

  [[nodiscard]] auto has_more_improvements() const noexcept -> bool {
    return !max_improvements.has_value() || improvements < *max_improvements;
  }
};

struct SystematicContext {
  // NOLINTBEGIN(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state;
  std::mt19937& random_engine;
  SearchRun& run;
  LoopProgress& progress;
  Vector<int>& candidate_slots;
  int64_t candidate_probes = 0;
  // NOLINTEND(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)

  [[nodiscard]] auto check_budget() -> bool {
    ++candidate_probes;
    if ((candidate_probes & SYSTEMATIC_BUDGET_POLL_MASK) != 0) {
      return false;
    }
    if (run.check_budget(true)) {
      progress.stopped = true;
      return true;
    }
    return false;
  }
};

void record_improvement(SlotState& state, SearchRun& run, LoopProgress& progress) {
  progress.consecutive_failures = 0;
  ++progress.improvements;
  const bool improved = run.record_candidate(state);
  if (!run.step_iteration(improved)) {
    progress.stopped = true;
    return;
  }
  if (progress.has_more_improvements() && run.check_budget(true)) {
    progress.stopped = true;
  }
}

void record_failure(SearchRun& run, LoopProgress& progress) {
  ++progress.consecutive_failures;
  if (!run.step_iteration(false)) {
    progress.stopped = true;
  }
}

[[nodiscard]] auto can_continue(SearchRun& run, LoopProgress& progress) -> bool {
  if (progress.stopped || !progress.within_limits() || run.check_budget()) {
    progress.stopped = true;
    return false;
  }
  return true;
}

void run_stochastic_local_search_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  LoopProgress progress{
      .max_improvements = params.max_improvements(),
      .patience = params.patience(),
  };

  while (progress.within_limits()) {
    if (run.check_budget()) {
      break;
    }
    const std::optional<NeighborhoodMove> move =
        sample_neighborhood_move(state, params.move_probabilities(), random_engine);
    const double tolerance = SearchRun::improvement_tolerance(state.penalty());
    if (move.has_value() && move->delta < -tolerance) {
      apply_neighborhood_move(state, *move);
      record_improvement(state, run, progress);
    } else {
      record_failure(run, progress);
    }
    if (progress.stopped) {
      break;
    }
  }
}

[[nodiscard]] auto try_exam_1_move(SystematicContext& context, int exam) -> bool {
  const int current_slot = context.state.assigned_slot(exam);
  context.candidate_slots.clear();
  for (int slot : context.state.conflict_free_slots(exam)) {
    if (slot != current_slot && context.state.can_fit_capacity(exam, slot)) {
      context.candidate_slots.push_back(slot);
    }
  }
  std::ranges::shuffle(context.candidate_slots, context.random_engine);

  for (int new_slot : context.candidate_slots) {
    if (context.check_budget()) {
      return false;
    }
    const double delta = context.state.delta_penalty(exam, new_slot);
    const double tolerance = SearchRun::improvement_tolerance(context.state.penalty());
    if (delta < -tolerance) {
      context.state.apply_move(exam, new_slot, delta);
      record_improvement(context.state, context.run, context.progress);
      return true;
    }
  }
  record_failure(context.run, context.progress);
  return false;
}

[[nodiscard]] auto try_exam_kempe(SystematicContext& context, int exam) -> bool {
  const int current_slot = context.state.assigned_slot(exam);
  context.candidate_slots.clear();
  for (int slot : context.state.problem().feasible_slots_by_exam[exam]) {
    if (slot != current_slot) {
      context.candidate_slots.push_back(slot);
    }
  }
  std::ranges::shuffle(context.candidate_slots, context.random_engine);

  for (int target_slot : context.candidate_slots) {
    if (context.check_budget()) {
      return false;
    }
    const std::optional<double> delta = context.state.prepare_kempe_chain(exam, target_slot);
    const double tolerance = SearchRun::improvement_tolerance(context.state.penalty());
    if (delta.has_value() && *delta < -tolerance) {
      context.state.apply_prepared_kempe_chain(*delta);
      record_improvement(context.state, context.run, context.progress);
      return true;
    }
  }
  record_failure(context.run, context.progress);
  return false;
}

[[nodiscard]] auto try_exam_swap(
    SystematicContext& context,
    const Vector<int>& exam_order,
    int first_index
) -> bool {
  const int exam_1 = exam_order[first_index];
  const int slot_1 = context.state.assigned_slot(exam_1);
  for (int second_index = first_index + 1; second_index < exam_order.size(); ++second_index) {
    if (context.check_budget()) {
      return false;
    }
    const int exam_2 = exam_order[second_index];
    if (context.state.assigned_slot(exam_2) == slot_1 || !context.state.can_swap(exam_1, exam_2)) {
      continue;
    }
    const double delta = context.state.delta_swap(exam_1, exam_2);
    const double tolerance = SearchRun::improvement_tolerance(context.state.penalty());
    if (delta < -tolerance) {
      context.state.apply_swap(exam_1, exam_2, delta);
      record_improvement(context.state, context.run, context.progress);
      return true;
    }
  }
  record_failure(context.run, context.progress);
  return false;
}

[[nodiscard]] auto run_1_move_pass(SystematicContext& context, const Vector<int>& exam_order)
    -> bool {
  bool pass_improved = false;
  for (int exam : exam_order) {
    if (!can_continue(context.run, context.progress)) {
      break;
    }
    if (try_exam_1_move(context, exam)) {
      pass_improved = true;
    }
  }
  return pass_improved;
}

[[nodiscard]] auto run_kempe_pass(SystematicContext& context, const Vector<int>& exam_order)
    -> bool {
  for (int exam : exam_order) {
    if (!can_continue(context.run, context.progress)) {
      return false;
    }
    if (try_exam_kempe(context, exam)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] auto run_swap_pass(SystematicContext& context, const Vector<int>& exam_order)
    -> bool {
  for (int index = 0; index + 1 < exam_order.size(); ++index) {
    if (!can_continue(context.run, context.progress)) {
      return false;
    }
    if (try_exam_swap(context, exam_order, index)) {
      return true;
    }
  }
  return false;
}

void run_systematic_local_search_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  const ProblemData& problem = state.problem();
  const bool allow_1_move = params.prob_1_move() > 0.0;
  const bool allow_kempe = params.prob_kempe() > 0.0;
  const bool allow_swap =
      (1.0 - params.prob_1_move() - params.prob_kempe()) > SWAP_PROBABILITY_EPSILON;
  if (allow_1_move) {
    state.enable_delta_table();
  }

  LoopProgress progress{
      .max_improvements = params.max_improvements(),
      .patience = std::nullopt,
  };

  Vector<int> exam_order(problem.num_exams);
  std::iota(exam_order.begin(), exam_order.end(), 0);
  Vector<int> candidate_slots;
  candidate_slots.reserve(problem.num_slots);

  SystematicContext context{
      .state = state,
      .random_engine = random_engine,
      .run = run,
      .progress = progress,
      .candidate_slots = candidate_slots,
  };

  while (!progress.stopped && progress.within_limits()) {
    std::ranges::shuffle(exam_order, random_engine);
    bool pass_improved = allow_1_move && run_1_move_pass(context, exam_order);
    if (!progress.stopped && !pass_improved && allow_kempe) {
      pass_improved = run_kempe_pass(context, exam_order);
    }
    if (!progress.stopped && !pass_improved && allow_swap) {
      pass_improved = run_swap_pass(context, exam_order);
    }
    if (!pass_improved) {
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
  const bool may_search = !params.max_improvements().has_value() || *params.max_improvements() > 0;
  validate_stopping_condition(
      params.patience().has_value() || !may_search || params.systematic(),
      budget,
      bool(callback),
      "LS.patience"
  );
  return run_trajectory_search(
      problem,
      schedule,
      eval_params,
      budget,
      base_seed,
      callback,
      DEFAULT_TRAJECTORY_POLLING,
      [&params](SlotState& state, std::mt19937& random_engine, SearchRun& run) -> void {
        if (params.systematic()) {
          run_systematic_local_search_loop(state, params, random_engine, run);
        } else {
          run_stochastic_local_search_loop(state, params, random_engine, run);
        }
      }
  );
}

}  // namespace cetp::slots::local_search
