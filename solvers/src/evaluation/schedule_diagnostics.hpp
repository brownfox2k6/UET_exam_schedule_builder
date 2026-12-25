#pragma once

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"

namespace cetp::evaluation {

/** Non-throwing Stage-1 feasibility and objective diagnostics for any complete schedule. */
struct ScheduleDiagnostics {
  // NOLINTBEGIN(*-non-private-*)
  double proximity_penalty = 0.0;
  double high_load_penalty = 0.0;
  int student_conflicts = 0;
  int student_conflict_pairs = 0;
  int pool_violations = 0;
  int infeasible_slot_assignments = 0;
  // NOLINTEND(*-non-private-*)

  [[nodiscard]] constexpr auto total_penalty() const noexcept -> double {
    return proximity_penalty + high_load_penalty;
  }

  [[nodiscard]] constexpr auto stage_1_feasible() const noexcept -> bool {
    return student_conflicts == 0 && pool_violations == 0 && infeasible_slot_assignments == 0;
  }

  friend auto operator==(const ScheduleDiagnostics&, const ScheduleDiagnostics&) noexcept
      -> bool = default;
};

/**
 * Diagnoses a complete schedule against Stage-1 rules without throwing on feasibility violations.
 *
 * Throws `std::invalid_argument` only for structural input errors (schedule length mismatch or
 * out-of-range slot index). Conflicting exam pairs occupying the same slot are counted in
 * `student_conflicts` and `student_conflict_pairs` and excluded from `proximity_penalty`.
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
