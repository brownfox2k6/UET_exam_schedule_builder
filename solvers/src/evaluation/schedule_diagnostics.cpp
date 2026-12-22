#include "evaluation/schedule_diagnostics.hpp"

#include "domain/problem_data.hpp"
#include "domain/room_pool.hpp"
#include "domain/schedule_validation.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "utils/matrix.hpp"

namespace cetp::evaluation {

auto diagnose_schedule(const ProblemData& problem, ScheduleView schedule, const Params& params)
    -> ScheduleDiagnostics {
  const Stage1FeasibilityReport feasibility = check_stage_1_feasibility(problem, schedule);
  const PenaltyBreakdown breakdown =
      SlotEvaluator(problem, params)
          .evaluate_schedule_breakdown(
              {.schedule = schedule, .slot_loads = &feasibility.slot_loads}
          );
  return {
      .proximity_penalty = breakdown.proximity_penalty,
      .high_load_penalty = breakdown.high_load_penalty,
      .student_conflicts = feasibility.student_conflicts,
      .student_conflict_pairs = feasibility.student_conflict_pairs,
      .pool_violations = feasibility.pool_violations,
      .infeasible_slot_assignments = feasibility.infeasible_slot_assignments,
  };
}

auto evaluate_schedule(const ProblemData& problem, ScheduleView schedule, const Params& params)
    -> double {
  const Matrix<SlotLoad> slot_loads = validate_schedule(problem, schedule);
  return SlotEvaluator(problem, params)
      .evaluate_schedule({.schedule = schedule, .slot_loads = &slot_loads});
}

}  // namespace cetp::evaluation
