#pragma once

#include <cstdint>
#include <stdexcept>

#include "domain/types.hpp"
#include "utils/jagged_array.hpp"
#include "utils/span.hpp"

namespace cetp::rooms {

// Ordered from best outcome to most severe failure so status aggregation is simply `std::max`.
enum class RoomAssignmentStatus : int8_t { OPTIMAL, FEASIBLE, UNKNOWN, INFEASIBLE };

/** Returns true when `status` represents a valid (optimal or feasible) room allocation. */
[[nodiscard]] constexpr auto is_found(RoomAssignmentStatus status) noexcept -> bool {
  return status == RoomAssignmentStatus::OPTIMAL || status == RoomAssignmentStatus::FEASIBLE;
}

/**
 * Room allocation for a fixed schedule.
 * Room IDs are stored per section in a flat `JaggedArray` (including ID zero).
 */
struct RoomAssignment {
  RoomAssignmentStatus status = RoomAssignmentStatus::UNKNOWN;
  JaggedArray<RoomId> rooms_by_section{};  // NOLINT(readability-redundant-member-init)
  int64_t extra_campuses = 0;
  int64_t unused_capacity = 0;
  double elapsed_seconds = 0.0;
  int non_empty_slot_count = 0;
  int optimal_slot_count = 0;
  int suboptimal_slot_count = 0;
  double max_slot_elapsed_seconds = 0.0;
  double total_objective_gap = 0.0;
  double max_slot_relative_gap = 0.0;

  [[nodiscard]] auto is_found() const noexcept -> bool { return rooms::is_found(status); }

  [[nodiscard]] auto room_count() const noexcept -> int { return rooms_by_section.num_elements(); }

  [[nodiscard]] auto rooms_for_section(SectionId section_id) const -> Span<const RoomId> {
    if (section_id < 0 || section_id >= rooms_by_section.num_rows()) {
      throw std::out_of_range("Section index out of range");
    }
    return rooms_by_section[section_id];
  }

  friend auto operator==(const RoomAssignment&, const RoomAssignment&) -> bool = default;
};  // struct RoomAssignment

}  // namespace cetp::rooms
