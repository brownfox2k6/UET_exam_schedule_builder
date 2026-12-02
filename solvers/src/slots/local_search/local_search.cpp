#include "slots/local_search/local_search.hpp"

#include <cstdint>
#include <random>

#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "problem_data.hpp"
#include "schedule_validation.hpp"
#include "slots/local_search/params.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::local_search {
namespace {

constexpr double EPSILON = SearchRun::MIN_IMPROVEMENT;
constexpr int CLOCK_CHECK_MASK = 255;
constexpr int CALLBACK_POLL_MASK = 1023;
constexpr int RECOMPUTE_PENALTY_MASK = 4095;

[[nodiscard]] auto try_random_move(SlotState& state, std::mt19937& random_engine) -> bool {
  const int exam = random_int(random_engine, 0, state.problem().num_exams);
  if (state.conflict_free_count(exam) <= 1) {
    return false;
  }
  const int new_slot = state.sample_random_conflict_free_slot(exam, random_engine);
  if (!state.can_move(exam, new_slot)) {
    return false;
  }
  const double delta = state.delta_penalty(exam, new_slot);
  if (delta >= -EPSILON) {
    return false;
  }
  state.apply_move(exam, new_slot, delta);
  return true;
}

[[nodiscard]] auto try_random_swap(SlotState& state, std::mt19937& random_engine) -> bool {
  const int num_exams = state.problem().num_exams;
  const int exam_1 = random_int(random_engine, 0, num_exams);
  const int exam_2 = random_int(random_engine, 0, num_exams);
  if (exam_1 == exam_2 || !state.can_swap(exam_1, exam_2)) {
    return false;
  }
  const double delta = state.delta_swap(exam_1, exam_2);
  if (delta >= -EPSILON) {
    return false;
  }
  state.apply_swap(exam_1, exam_2, delta);
  return true;
}

[[nodiscard]] auto try_random_kempe(SlotState& state, std::mt19937& random_engine) -> bool {
  const ProblemData& problem = state.problem();
  if (problem.num_slots <= 1) {
    return false;
  }
  const int seed_exam = random_int(random_engine, 0, problem.num_exams);
  const Span<const int> feasible = problem.feasible_slots_by_exam[seed_exam];
  if (feasible.size() <= 1) {
    return false;
  }
  const int target_slot = feasible[random_int(random_engine, 0, feasible.size())];
  return state.try_kempe_chain(seed_exam, target_slot, [](double delta) -> bool {
    return delta < -EPSILON;
  });
}

[[nodiscard]] auto try_random_step(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine
) -> bool {
  const double draw = random_double(random_engine, 0.0, 1.0);
  if (draw < params.prob_1_move()) {
    return try_random_move(state, random_engine);
  }
  if (draw < params.prob_1_move() + params.prob_kempe()) {
    return try_random_kempe(state, random_engine);
  }
  return try_random_swap(state, random_engine);
}

}  // namespace

auto improve_in_place(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    const SearchClock* clock
) -> ImproveStats {
  ImproveStats statistics;
  int consecutive_failures = 0;

  while (statistics.improvements < params.max_improvements()
         && consecutive_failures < params.patience()) {
    if (clock != nullptr && (statistics.iterations & CLOCK_CHECK_MASK) == 0
        && clock->is_expired()) {
      statistics.stopped_early = true;
      break;
    }

    ++statistics.iterations;
    if (try_random_step(state, params, random_engine)) {
      consecutive_failures = 0;
      ++statistics.improvements;
      if ((statistics.improvements & RECOMPUTE_PENALTY_MASK) == 0) {
        state.recompute_penalty();
      }
      continue;
    }

    ++consecutive_failures;
  }

  return statistics;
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

  SearchRun run(budget, &callback, &evaluator, CLOCK_CHECK_MASK, CALLBACK_POLL_MASK);
  run.record_initial(state);

  int improvements = 0;
  int consecutive_failures = 0;

  while (improvements < params.max_improvements() && consecutive_failures < params.patience()) {
    if (run.check_budget()) {
      break;
    }

    if (try_random_step(state, params, random_engine)) {
      consecutive_failures = 0;
      ++improvements;
      if ((improvements & RECOMPUTE_PENALTY_MASK) == 0) {
        state.recompute_penalty();
      }
      const bool improved = run.record_candidate(state.assigned_slots(), state.penalty());
      if (!run.step_iteration(improved) || run.check_budget(true)) {
        break;
      }
      continue;
    }

    ++consecutive_failures;
    if (!run.step_iteration(false)) {
      break;
    }
  }

  return run.finalize();
}

}  // namespace cetp::slots::local_search
