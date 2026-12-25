#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "utils/jagged_array.hpp"

namespace cetp::rooms {

/** Non-throwing Stage-2 feasibility and objective diagnostics for a room assignment. */
struct RoomAssignmentDiagnostics {
  // NOLINTBEGIN(*-non-private-*)
  int room_count = 0;
  int64_t extra_campuses = 0;
  int64_t unused_capacity = 0;
  int shared_room_conflicts = 0;
  int unassigned_sections = 0;
  int duplicate_room_assignments = 0;
  int infeasible_room_assignments = 0;
  int multi_campus_sections = 0;
  int capacity_violations = 0;
  int room_count_violations = 0;
  // NOLINTEND(*-non-private-*)

  [[nodiscard]] constexpr auto stage_2_feasible() const noexcept -> bool {
    return shared_room_conflicts == 0 && unassigned_sections == 0 && duplicate_room_assignments == 0
           && infeasible_room_assignments == 0 && multi_campus_sections == 0
           && capacity_violations == 0 && room_count_violations == 0;
  }

  friend auto operator==(
      const RoomAssignmentDiagnostics&,
      const RoomAssignmentDiagnostics&
  ) noexcept -> bool = default;
};  // struct RoomAssignmentDiagnostics

/**
 * Diagnoses a room assignment for `schedule` against Stage-2 rules without throwing on
 * feasibility violations.
 */
[[nodiscard]] auto diagnose_room_assignment(
    const ProblemData& problem,
    ScheduleView schedule,
    const JaggedArray<RoomId>& rooms_by_section
) -> RoomAssignmentDiagnostics;

}  // namespace cetp::rooms
