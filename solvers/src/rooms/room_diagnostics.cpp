#include "rooms/room_diagnostics.hpp"

#include <algorithm>
#include <cstdint>

#include "domain/problem_data.hpp"
#include "utils/exception.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::rooms {
namespace {

constexpr int UNSET_STAMP = -1;

void validate_diagnostic_inputs(
    const ProblemData& problem,
    Span<const int> schedule,
    const JaggedArray<int>& rooms_by_section
) {
  if (schedule.size() != problem.num_exams) {
    throw invalid_argument(
        "Schedule length ({}) must match the number of exams ({})",
        schedule.size(),
        problem.num_exams
    );
  }
  for (int exam : problem.exams()) {
    const int slot = schedule[exam];
    if (slot < 0 || slot >= problem.num_slots) {
      throw invalid_argument(
          "Exam '{}' assigned to out-of-range slot {}", problem.exam_codes[exam], slot
      );
    }
  }
  if (rooms_by_section.num_rows() != problem.num_sections) {
    throw invalid_argument(
        "Room assignments length ({}) must match the number of sections ({})",
        rooms_by_section.num_rows(),
        problem.num_sections
    );
  }
  for (int section : problem.sections()) {
    for (int room : rooms_by_section[section]) {
      if (room < 0 || room >= problem.num_rooms) {
        throw invalid_argument(
            "Section '{}' assigned to out-of-range room {}", problem.section_codes[section], room
        );
      }
    }
  }
}

struct SectionSummary {
  int unique_rooms = 0;
  int64_t unique_capacity = 0;
  bool spans_multiple_campuses = false;
};

class RoomDiagnosticsAccumulator {
public:
  RoomDiagnosticsAccumulator(const ProblemData& problem, Span<const int> schedule)
      : problem_(problem),
        schedule_(schedule),
        slot_room_occupants_(problem.num_slots, problem.num_rooms, 0),
        seated_opened_rooms_(problem.num_slots, problem.num_rooms, 0),
        seen_room_stamp_(problem.num_rooms, UNSET_STAMP),
        exam_location_stamp_(problem.num_locations, UNSET_STAMP) {}

  [[nodiscard]] auto compute(const JaggedArray<int>& rooms_by_section)
      -> RoomAssignmentDiagnostics {
    for (int exam : problem_.exams()) {
      accumulate_exam(exam, rooms_by_section);
    }
    diagnostics_.unused_capacity = seated_opened_capacity_ - seated_students_;
    return diagnostics_;
  }

private:
  void accumulate_exam(int exam, const JaggedArray<int>& rooms_by_section) {
    const int slot = schedule_[exam];
    int exam_distinct_locations = 0;
    for (int section : problem_.sections_of_exam(exam)) {
      accumulate_section(
          {.exam = exam, .slot = slot, .section = section},
          rooms_by_section[section],
          exam_distinct_locations
      );
    }
    if (exam_distinct_locations > 1) {
      diagnostics_.extra_locations += exam_distinct_locations - 1;
    }
  }

  struct SectionContext {
    int exam = 0;
    int slot = 0;
    int section = 0;
  };

  void accumulate_section(
      SectionContext context,
      Span<const int> assigned_rooms,
      int& exam_distinct_locations
  ) {
    const bool single_room = problem_.section_single_room[context.section];
    if (!single_room) {
      seated_students_ += int64_t(problem_.section_student_counts[context.section]);
    }
    if (assigned_rooms.empty()) {
      ++diagnostics_.unassigned_sections;
      return;
    }

    const SectionSummary summary =
        inspect_section_rooms(context, assigned_rooms, single_room, exam_distinct_locations);

    if (summary.spans_multiple_campuses) {
      ++diagnostics_.multi_campus_sections;
    }
    if (single_room) {
      if (summary.unique_rooms != 1) {
        ++diagnostics_.room_count_violations;
      }
      return;
    }
    if (summary.unique_rooms < problem_.section_min_rooms[context.section]) {
      ++diagnostics_.room_count_violations;
    }
    if (summary.unique_capacity < int64_t(problem_.section_student_counts[context.section])) {
      ++diagnostics_.capacity_violations;
    }
  }

  [[nodiscard]] auto inspect_section_rooms(
      SectionContext context,
      Span<const int> assigned_rooms,
      bool single_room,
      int& exam_distinct_locations
  ) -> SectionSummary {
    SectionSummary summary;
    int first_location = UNSET_STAMP;
    const auto feasible_rooms = problem_.feasible_rooms_by_section[context.section];

    for (int room : assigned_rooms) {
      if (seen_room_stamp_[room] == context.section) {
        ++diagnostics_.duplicate_room_assignments;
        continue;
      }
      seen_room_stamp_[room] = context.section;
      ++summary.unique_rooms;
      summary.unique_capacity += int64_t(problem_.room_capacities[room]);

      if (!std::ranges::binary_search(feasible_rooms, room)) {
        ++diagnostics_.infeasible_room_assignments;
      }

      const int location = problem_.room_location_ids[room];
      if (first_location == UNSET_STAMP) {
        first_location = location;
      } else if (location != first_location) {
        summary.spans_multiple_campuses = true;
      }
      if (exam_location_stamp_[location] != context.exam) {
        exam_location_stamp_[location] = context.exam;
        ++exam_distinct_locations;
      }

      int& occupants = slot_room_occupants_[context.slot, room];
      if (occupants == 0) {
        ++diagnostics_.room_count;
      } else if (occupants == 1) {
        ++diagnostics_.shared_room_conflicts;
      }
      ++occupants;

      if (!single_room && seated_opened_rooms_[context.slot, room] == 0) {
        seated_opened_rooms_[context.slot, room] = 1;
        seated_opened_capacity_ += int64_t(problem_.room_capacities[room]);
      }
    }

    return summary;
  }

  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  const ProblemData& problem_;
  Span<const int> schedule_;
  Matrix<int> slot_room_occupants_;
  Matrix<uint8_t> seated_opened_rooms_;
  Vector<int> seen_room_stamp_;
  Vector<int> exam_location_stamp_;
  int64_t seated_opened_capacity_ = 0;
  int64_t seated_students_ = 0;
  RoomAssignmentDiagnostics diagnostics_;
};

}  // namespace

auto diagnose_room_assignment(
    const ProblemData& problem,
    Span<const int> schedule,
    const JaggedArray<int>& rooms_by_section
) -> RoomAssignmentDiagnostics {
  validate_diagnostic_inputs(problem, schedule, rooms_by_section);
  return RoomDiagnosticsAccumulator(problem, schedule).compute(rooms_by_section);
}

}  // namespace cetp::rooms
