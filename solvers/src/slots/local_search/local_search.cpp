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
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::local_search {
namespace {

constexpr double SWAP_PROBABILITY_EPSILON = 1e-12;
constexpr int64_t SYSTEMATIC_BUDGET_POLL_MASK = 255;

struct LoopProgress {
  // NOLINTBEGIN(*-non-private-*)
  int64_t max_improvements = INT64_MAX;
  int64_t patience = INT64_MAX;
  int64_t improvements = 0;
  int64_t consecutive_failures = 0;
  bool stopped = false;
  // NOLINTEND(*-non-private-*)

  [[nodiscard]] auto within_limits() const noexcept -> bool {
    return improvements < max_improvements && consecutive_failures < patience;
  }

  [[nodiscard]] auto has_more_improvements() const noexcept -> bool {
    return improvements < max_improvements;
  }
};

[[nodiscard]] auto record_improvement(SlotState& state, SearchRun& run, LoopProgress& progress)
    -> bool {
  const bool improved = run.record_candidate(state);
  if (improved) {
    progress.consecutive_failures = 0;
    ++progress.improvements;
  } else {
    ++progress.consecutive_failures;
  }
  if (!run.step_iteration(improved)) {
    progress.stopped = true;
    return improved;
  }
  if (progress.has_more_improvements() && run.check_budget(true)) {
    progress.stopped = true;
  }
  return improved;
}

void record_failure(SearchRun& run, LoopProgress& progress) {
  ++progress.consecutive_failures;
  if (!run.step_iteration(false)) {
    progress.stopped = true;
  }
}

class SystematicContext {
public:
  SystematicContext(
      SlotState& state,
      std::mt19937& random_engine,
      SearchRun& run,
      LoopProgress& progress,
      Vector<int>& candidate_slots
  )
      : state_(state),
        random_engine_(random_engine),
        run_(run),
        progress_(progress),
        candidate_slots_(candidate_slots) {}

  [[nodiscard]] auto run_1_move_pass(const Vector<int>& exam_order) -> bool {
    bool pass_improved = false;
    for (int exam : exam_order) {
      if (!can_continue()) {
        break;
      }
      if (try_exam_1_move(exam)) {
        pass_improved = true;
      }
    }
    return pass_improved;
  }

  [[nodiscard]] auto run_kempe_pass(const Vector<int>& exam_order) -> bool {
    for (int exam : exam_order) {
      if (!can_continue()) {
        return false;
      }
      if (try_exam_kempe(exam)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] auto run_swap_pass(const Vector<int>& exam_order) -> bool {
    for (int index = 0; index + 1 < exam_order.size(); ++index) {
      if (!can_continue()) {
        return false;
      }
      if (try_exam_swap(exam_order, index)) {
        return true;
      }
    }
    return false;
  }

private:
  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state_;
  std::mt19937& random_engine_;
  SearchRun& run_;
  LoopProgress& progress_;
  Vector<int>& candidate_slots_;
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)
  int64_t candidate_probes_ = 0;

  [[nodiscard]] auto check_budget() -> bool {
    ++candidate_probes_;
    if ((candidate_probes_ & SYSTEMATIC_BUDGET_POLL_MASK) != 0) {
      return false;
    }
    if (run_.check_budget(true)) {
      progress_.stopped = true;
      return true;
    }
    return false;
  }

  [[nodiscard]] auto can_continue() -> bool {
    if (progress_.stopped || !progress_.within_limits() || run_.check_budget()) {
      progress_.stopped = true;
      return false;
    }
    return true;
  }

  [[nodiscard]] auto try_exam_1_move(int exam) -> bool {
    const int current_slot = state_.assigned_slot(exam);
    candidate_slots_.clear();
    for (int slot : state_.conflict_free_slots(exam)) {
      if (slot != current_slot && state_.can_fit_capacity(exam, slot)) {
        candidate_slots_.push_back(slot);
      }
    }
    std::ranges::shuffle(candidate_slots_, random_engine_);

    for (int new_slot : candidate_slots_) {
      if (check_budget()) {
        return false;
      }
      const double delta = state_.delta_penalty(exam, new_slot);
      const double tolerance = SearchRun::improvement_tolerance(state_.penalty());
      if (delta < -tolerance) {
        state_.apply_move(exam, new_slot, delta);
        return record_improvement(state_, run_, progress_);
      }
    }
    record_failure(run_, progress_);
    return false;
  }

  [[nodiscard]] auto try_exam_kempe(int exam) -> bool {
    const int current_slot = state_.assigned_slot(exam);
    candidate_slots_.clear();
    for (int slot : state_.problem().feasible_slots_by_exam[exam]) {
      if (slot != current_slot) {
        candidate_slots_.push_back(slot);
      }
    }
    std::ranges::shuffle(candidate_slots_, random_engine_);

    for (int target_slot : candidate_slots_) {
      if (check_budget()) {
        return false;
      }
      const std::optional<double> delta = state_.prepare_kempe_chain(exam, target_slot);
      const double tolerance = SearchRun::improvement_tolerance(state_.penalty());
      if (delta.has_value() && *delta < -tolerance) {
        state_.apply_prepared_kempe_chain(*delta);
        return record_improvement(state_, run_, progress_);
      }
    }
    record_failure(run_, progress_);
    return false;
  }

  [[nodiscard]] auto try_exam_swap(const Vector<int>& exam_order, int first_index) -> bool {
    const int exam_1 = exam_order[first_index];
    const int slot_1 = state_.assigned_slot(exam_1);
    for (int second_index = first_index + 1; second_index < exam_order.size(); ++second_index) {
      if (check_budget()) {
        return false;
      }
      const int exam_2 = exam_order[second_index];
      if (state_.assigned_slot(exam_2) == slot_1 || !state_.can_swap(exam_1, exam_2)) {
        continue;
      }
      const double delta = state_.delta_swap(exam_1, exam_2);
      const double tolerance = SearchRun::improvement_tolerance(state_.penalty());
      if (delta < -tolerance) {
        state_.apply_swap(exam_1, exam_2, delta);
        return record_improvement(state_, run_, progress_);
      }
    }
    record_failure(run_, progress_);
    return false;
  }
};

void run_stochastic_local_search_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  LoopProgress progress{
      .max_improvements = resolve_optional_limit(params.max_improvements()),
      .patience = resolve_optional_limit(params.patience()),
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
      (void)record_improvement(state, run, progress);
    } else {
      record_failure(run, progress);
    }
    if (progress.stopped) {
      break;
    }
  }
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

  // Systematic mode terminates naturally at a local optimum, so ignore stochastic `patience`
  // (whose default is 100) to avoid aborting a full neighborhood pass prematurely.
  LoopProgress progress{
      .max_improvements = resolve_optional_limit(params.max_improvements()),
      .patience = INT64_MAX,
  };

  Vector<int> exam_order(problem.num_exams);
  std::iota(exam_order.begin(), exam_order.end(), 0);
  Vector<double> exam_penalties;
  if (params.guided_prob() > 0.0) {
    exam_penalties.assign(problem.num_exams, 0.0);
  }
  Vector<int> candidate_slots;
  candidate_slots.reserve(problem.num_slots);

  SystematicContext context(state, random_engine, run, progress, candidate_slots);

  while (!progress.stopped && progress.within_limits()) {
    std::ranges::shuffle(exam_order, random_engine);
    if (params.guided_prob() > 0.0
        && random_double(random_engine, 0.0, 1.0) < params.guided_prob()) {
      for (int exam : problem.exams()) {
        exam_penalties[exam] = state.exam_penalty(exam);
      }
      std::ranges::stable_sort(exam_order, [&exam_penalties](int left, int right) -> bool {
        return exam_penalties[left] > exam_penalties[right];
      });
    }
    bool pass_improved = allow_1_move && context.run_1_move_pass(exam_order);
    if (!progress.stopped && !pass_improved && allow_kempe) {
      pass_improved = context.run_kempe_pass(exam_order);
    }
    if (!progress.stopped && !pass_improved && allow_swap) {
      pass_improved = context.run_swap_pass(exam_order);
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
