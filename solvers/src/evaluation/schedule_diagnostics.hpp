#pragma once

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"

namespace cetp::evaluation {

/** Non-throwing Stage-1 feasibility and objective diagnostics for any complete schedule. */
struct ScheduleDiagnostics {
  double proximity_penalty = 0.0;
  double high_load_penalty = 0.0;
  int weighted_student_conflicts = 0;
  int conflicting_exam_pairs = 0;
  int pool_violations = 0;
  int ineligible_slot_assignments = 0;

  [[nodiscard]] constexpr auto total_penalty() const noexcept -> double {
    return proximity_penalty + high_load_penalty;
  }

  [[nodiscard]] constexpr auto is_stage_1_feasible() const noexcept -> bool {
    return weighted_student_conflicts == 0 && pool_violations == 0
           && ineligible_slot_assignments == 0;
  }

  friend auto operator==(const ScheduleDiagnostics&, const ScheduleDiagnostics&) noexcept
      -> bool = default;
};

/**
 * Diagnoses a complete schedule against Stage-1 rules without throwing on feasibility violations.
 *
 * Throws `std::invalid_argument` only for structural input errors (schedule length mismatch or
 * out-of-range slot index). Conflicting exam pairs occupying the same slot are counted in
 * `weighted_student_conflicts` and `conflicting_exam_pairs` and excluded from `proximity_penalty`.
 */
[[nodiscard]] auto diagnose_schedule(
    const ProblemData& problem,
    ScheduleView schedule,
    const Params& params
) -> ScheduleDiagnostics;

/** Validates `schedule` against Stage-1 rules and returns its exact Stage-1 penalty. */
[[nodiscard]] auto evaluate_schedule(
    const ProblemData& problem,
    ScheduleView schedule,
    const Params& params
) -> double;

}  // namespace cetp::evaluation
