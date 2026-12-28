#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "bindings/common.hpp"  // IWYU pragma: keep
#include "bindings/register.hpp"
#include "domain/exam.hpp"
#include "domain/problem_data.hpp"
#include "domain/room.hpp"
#include "domain/schedule_validation.hpp"
#include "domain/types.hpp"
#include "utils/vector.hpp"

namespace cetp::bindings {
namespace {

using nb::literals::operator""_a;

}  // namespace

void bind_domain(nb::module_& module) {
  auto exam_section = nb::class_<ExamSection>(module, "ExamSection");
  exam_section.def(
      nb::init<std::string, Vector<std::string>, Vector<std::string>, bool>(),
      "code"_a,
      "students"_a,
      "eligible_rooms"_a,
      "is_single_room"_a = false
  );
  exam_section.def_prop_ro("code", &ExamSection::code);
  exam_section.def_prop_ro("students", &ExamSection::students);
  exam_section.def_prop_ro("eligible_rooms", &ExamSection::eligible_rooms);
  exam_section.def_prop_ro("is_single_room", &ExamSection::is_single_room);

  auto exam = nb::class_<Exam>(module, "Exam");
  exam.def(
      nb::init<std::string, int, Vector<ExamSection>, Vector<Timestamp>>(),
      "code"_a,
      "credits"_a,
      "sections"_a,
      "eligible_timestamps"_a
  );
  exam.def_prop_ro("code", &Exam::code);
  exam.def_prop_ro("credits", &Exam::credits);
  exam.def_prop_ro("student_count", &Exam::student_count);
  exam.def_prop_ro("sections", &Exam::sections);
  exam.def_prop_ro("eligible_timestamps", &Exam::eligible_timestamps);

  auto room = nb::class_<Room>(module, "Room");
  room.def(
      nb::init<std::string, int, std::string>(), "code"_a, "capacity"_a, "campus"_a = "default"
  );
  room.def_prop_ro("code", &Room::code);
  room.def_prop_ro("capacity", &Room::capacity);
  room.def_prop_ro("campus", &Room::campus);

  auto problem_class = nb::class_<ProblemData>(module, "ProblemData");
  problem_class.def(
      nb::init<const Vector<Exam>&, const Vector<Room>&>(),
      "exams"_a,
      "rooms"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );
  auto problem_exams = nb::class_<ProblemData::Exams>(problem_class, "Exams");
  problem_exams.def_ro("codes", &ProblemData::Exams::codes);
  problem_exams.def_prop_ro("count", &ProblemData::Exams::count);
  problem_exams.def("__len__", &ProblemData::Exams::count);

  auto problem_sections = nb::class_<ProblemData::Sections>(problem_class, "Sections");
  problem_sections.def_ro("codes", &ProblemData::Sections::codes);
  problem_sections.def_ro("exam_ids", &ProblemData::Sections::exam_ids);
  problem_sections.def_prop_ro("count", &ProblemData::Sections::count);
  problem_sections.def("__len__", &ProblemData::Sections::count);

  auto problem_rooms = nb::class_<ProblemData::Rooms>(problem_class, "Rooms");
  problem_rooms.def_ro("codes", &ProblemData::Rooms::codes);
  problem_rooms.def_ro("total_capacity", &ProblemData::Rooms::total_capacity);
  problem_rooms.def_prop_ro("count", &ProblemData::Rooms::count);
  problem_rooms.def("__len__", &ProblemData::Rooms::count);

  auto problem_campuses = nb::class_<ProblemData::Campuses>(problem_class, "Campuses");
  problem_campuses.def_ro("names", &ProblemData::Campuses::names);
  problem_campuses.def_prop_ro("count", &ProblemData::Campuses::count);
  problem_campuses.def("__len__", &ProblemData::Campuses::count);

  auto problem_slots = nb::class_<ProblemData::Slots>(problem_class, "Slots");
  problem_slots.def_ro("timestamps", &ProblemData::Slots::timestamps);
  problem_slots.def_prop_ro("count", &ProblemData::Slots::count);
  problem_slots.def("__len__", &ProblemData::Slots::count);

  auto problem_students = nb::class_<ProblemData::Students>(problem_class, "Students");
  problem_students.def_ro("codes", &ProblemData::Students::codes);
  problem_students.def_ro("total_enrollments", &ProblemData::Students::total_enrollments);
  problem_students.def_prop_ro("count", &ProblemData::Students::count);
  problem_students.def("__len__", &ProblemData::Students::count);

  auto problem_room_pools = nb::class_<ProblemData::RoomPools>(problem_class, "RoomPools");
  problem_room_pools.def_prop_ro("count", &ProblemData::RoomPools::count);
  problem_room_pools.def("__len__", &ProblemData::RoomPools::count);

  problem_class.def_ro("exams", &ProblemData::exams);
  problem_class.def_ro("sections", &ProblemData::sections);
  problem_class.def_ro("rooms", &ProblemData::rooms);
  problem_class.def_ro("campuses", &ProblemData::campuses);
  problem_class.def_ro("slots", &ProblemData::slots);
  problem_class.def_ro("students", &ProblemData::students);
  problem_class.def_ro("room_pools", &ProblemData::room_pools);

  module.def(
      "validate_schedule",
      [](const ProblemData& problem, const Schedule& schedule) -> void {
        validate_and_build_slot_loads(problem, schedule);
      },
      "problem"_a,
      "schedule"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );
}

}  // namespace cetp::bindings
