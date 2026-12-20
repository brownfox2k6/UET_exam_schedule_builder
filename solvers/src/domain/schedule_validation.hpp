#pragma once

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "utils/matrix.hpp"

namespace cetp {

/** Aggregate Stage-1 feasibility violation counts paired with computed per-slot room-pool loads. */
struct Stage1FeasibilityReport {
  Matrix<SlotLoad> slot_loads;
  int student_conflicts = 0;
  int student_conflict_pairs = 0;
  int pool_violations = 0;
  int infeasible_slot_assignments = 0;
};

/** Checks that `schedule` has length `num_exams` and every slot lies in `[0, num_slots)`. */
void validate_schedule_bounds(const ProblemData& problem, ScheduleView schedule);

/** Checks a complete schedule against slot-length, feasible-slot, and student-conflict rules. */
void validate_slot_conflicts(const ProblemData& problem, const Schedule& schedule);

/**
 * Checks a complete schedule against all Stage-1 feasibility rules and returns its computed
 * per-slot room-pool load matrix.
 */
[[nodiscard]] auto validate_schedule_and_compute_loads(
    const ProblemData& problem,
    ScheduleView schedule
) -> Matrix<SlotLoad>;

/** Checks a complete schedule against conflict rules and Stage-1 global/pool capacity bounds. */
void validate_schedule(const ProblemData& problem, const Schedule& schedule);

/**
 * Evaluates all Stage-1 feasibility rules without throwing on domain violations, returning counts
 * paired with the computed `Matrix<SlotLoad>`. Throws only on structural input errors.
 */
[[nodiscard]] auto check_stage_1_feasibility(const ProblemData& problem, ScheduleView schedule)
    -> Stage1FeasibilityReport;

}  // namespace cetp
