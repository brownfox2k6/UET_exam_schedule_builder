#include "rooms/room_diagnostics.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/schedule_validation.hpp"
#include "domain/types.hpp"
#include "utils/exception.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::rooms {
namespace {

void validate_diagnostic_inputs(
    const ProblemData& problem,
    ScheduleView schedule,
    const JaggedArray<RoomId>& rooms_by_section
) {
  validate_schedule_bounds(problem, schedule);
  if (rooms_by_section.num_rows() != problem.sections.count()) {
    throw invalid_argument(
        "Room assignments length ({}) must match the number of sections ({})",
        rooms_by_section.num_rows(),
        problem.sections.count()
    );
  }
  for (SectionId section : problem.sections.ids()) {
    for (RoomId room : rooms_by_section[section]) {
      if (room < 0 || room >= problem.rooms.count()) {
        throw invalid_argument(
            "Section '{}' assigned to out-of-range room {}", problem.sections.codes[section], room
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
  RoomDiagnosticsAccumulator(const ProblemData& problem, ScheduleView schedule)
      : problem_(&problem),
        schedule_(schedule),
        slot_room_occupant_counts_(problem.slots.count(), problem.rooms.count(), 0),
        seated_opened_rooms_(problem.slots.count(), problem.rooms.count(), 0),
        seen_room_stamp_(problem.rooms.count(), INVALID_SECTION),
        exam_campus_stamp_(problem.campuses.count(), INVALID_EXAM) {}

  [[nodiscard]] auto compute(const JaggedArray<RoomId>& rooms_by_section)
      -> RoomAssignmentDiagnostics {
    for (ExamId exam : problem_->exams.ids()) {
      accumulate_exam(exam, rooms_by_section);
    }
    diagnostics_.unused_capacity = seated_opened_capacity_ - seated_students_;
    return diagnostics_;
  }

private:
  void accumulate_exam(ExamId exam, const JaggedArray<RoomId>& rooms_by_section) {
    const SlotId slot = schedule_[exam];
    int exam_distinct_campuses = 0;
    for (SectionId section : problem_->exams.sections_of(exam)) {
      accumulate_section(
          {.exam = exam, .slot = slot, .section = section},
          rooms_by_section[section],
          exam_distinct_campuses
      );
    }
    if (exam_distinct_campuses > 1) {
      diagnostics_.extra_campuses += exam_distinct_campuses - 1;
    }
  }

  struct SectionContext {
    ExamId exam = 0;
    SlotId slot = 0;
    SectionId section = 0;
  };

  void accumulate_section(
      SectionContext context,
      Span<const RoomId> assigned_rooms,
      int& exam_distinct_campuses
  ) {
    const bool single_room = problem_->sections.is_single_room[context.section] != 0;
    if (!single_room) {
      seated_students_ += int64_t(problem_->sections.student_counts[context.section]);
    }
    if (assigned_rooms.empty()) {
      ++diagnostics_.unassigned_sections;
      return;
    }

    const SectionSummary summary =
        inspect_section_rooms(context, assigned_rooms, single_room, exam_distinct_campuses);

    if (summary.spans_multiple_campuses) {
      ++diagnostics_.multi_campus_sections;
    }
    if (single_room) {
      if (summary.unique_rooms != 1) {
        ++diagnostics_.room_count_violations;
      }
      return;
    }
    if (summary.unique_rooms < problem_->sections.min_rooms[context.section]) {
      ++diagnostics_.room_count_violations;
    }
    if (summary.unique_capacity < int64_t(problem_->sections.student_counts[context.section])) {
      ++diagnostics_.capacity_violations;
    }
  }

  [[nodiscard]] auto inspect_section_rooms(
      SectionContext context,
      Span<const RoomId> assigned_rooms,
      bool single_room,
      int& exam_distinct_campuses
  ) -> SectionSummary {
    SectionSummary summary;
    assert(!assigned_rooms.empty());
    const CampusId first_campus = problem_->rooms.campus_ids[assigned_rooms.front()];
    const auto eligible_rooms = problem_->sections.eligible_rooms[context.section];

    for (RoomId room : assigned_rooms) {
      if (seen_room_stamp_[room] == context.section) {
        ++diagnostics_.duplicate_room_assignments;
        continue;
      }
      seen_room_stamp_[room] = context.section;
      ++summary.unique_rooms;
      summary.unique_capacity += int64_t(problem_->rooms.capacities[room]);

      if (!std::ranges::binary_search(eligible_rooms, room)) {
        ++diagnostics_.ineligible_room_assignments;
      }

      const CampusId campus = problem_->rooms.campus_ids[room];
      if (campus != first_campus) {
        summary.spans_multiple_campuses = true;
      }
      if (exam_campus_stamp_[campus] != context.exam) {
        exam_campus_stamp_[campus] = context.exam;
        ++exam_distinct_campuses;
      }

      int& occupant_count = slot_room_occupant_counts_[context.slot, room];
      if (occupant_count == 0) {
        ++diagnostics_.room_count;
      } else if (occupant_count == 1) {
        ++diagnostics_.shared_room_conflicts;
      }
      ++occupant_count;

      if (!single_room && seated_opened_rooms_[context.slot, room] == 0) {
        seated_opened_rooms_[context.slot, room] = 1;
        seated_opened_capacity_ += int64_t(problem_->rooms.capacities[room]);
      }
    }

    return summary;
  }

  const ProblemData* problem_ = nullptr;
  ScheduleView schedule_;
  Matrix<int> slot_room_occupant_counts_;
  Matrix<uint8_t> seated_opened_rooms_;
  Vector<SectionId> seen_room_stamp_;
  Vector<ExamId> exam_campus_stamp_;
  int64_t seated_opened_capacity_ = 0;
  int64_t seated_students_ = 0;
  RoomAssignmentDiagnostics diagnostics_;
};

}  // namespace

auto diagnose_room_assignment(
    const ProblemData& problem,
    ScheduleView schedule,
    const JaggedArray<RoomId>& rooms_by_section
) -> RoomAssignmentDiagnostics {
  validate_diagnostic_inputs(problem, schedule, rooms_by_section);
  return RoomDiagnosticsAccumulator(problem, schedule).compute(rooms_by_section);
}

}  // namespace cetp::rooms
