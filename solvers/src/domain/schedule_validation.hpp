#pragma once

#include "domain/problem_data.hpp"
#include "domain/room_pool.hpp"
#include "domain/types.hpp"
#include "utils/matrix.hpp"

namespace cetp {

/** Aggregate Stage-1 feasibility violation counts paired with computed per-slot room-pool loads. */
struct Stage1FeasibilityReport {
  Matrix<SlotLoad> slot_loads;
  int weighted_student_conflicts = 0;
  int conflicting_exam_pairs = 0;
  int pool_violations = 0;
  int ineligible_slot_assignments = 0;
};

/**
 * Checks that `schedule` has length `exams.count()` and every slot lies in `[0, slots.count())`.
 */
void validate_schedule_bounds(const ProblemData& problem, ScheduleView schedule);

/** Checks a complete schedule against slot-length, bounds, eligible-slot, and conflict rules. */
void validate_slot_and_conflict_rules(const ProblemData& problem, ScheduleView schedule);

/**
 * Checks a complete schedule against all Stage-1 feasibility rules and returns its computed
 * per-slot room-pool load matrix.
 */
auto validate_and_build_slot_loads(const ProblemData& problem, ScheduleView schedule)
    -> Matrix<SlotLoad>;

/**
 * Evaluates all Stage-1 feasibility rules without throwing on domain violations, returning counts
 * paired with the computed `Matrix<SlotLoad>`. Throws only on structural input errors.
 */
[[nodiscard]] auto check_stage_1_feasibility(const ProblemData& problem, ScheduleView schedule)
    -> Stage1FeasibilityReport;

}  // namespace cetp
